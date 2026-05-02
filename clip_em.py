"""
CLIP as an EM Algorithm — PyTorch Implementation
=================================================
情報幾何的解釈：
  E-step: 現在のエンコーダを固定し、ソフトアライメント行列 Q を e-射影で計算
  M-step: Q を固定し、エンコーダを m-射影で更新

比較:
  標準CLIP  → hard EM (Q = one-hot)
  Sinkhorn  → doubly-stochastic soft EM
  EMT-CLIP  → 2温度 (τ_E, τ_M) による双対射影制御

依存: torch, torchvision, transformers, open_clip_torch, datasets
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

@dataclass
class EMCLIPConfig:
    # アーキテクチャ
    embed_dim: int = 512
    image_model: str = "ViT-B/32"       # open_clip モデル名
    text_model: str = "ViT-B/32"
    # EM ハイパーパラメータ
    tau_M: float = 0.07                  # M-step 温度 (損失スケーリング)
    tau_E: float = 0.25                  # E-step 温度 (ソフトターゲット鋭さ)
    sinkhorn_iters: int = 3              # Sinkhorn 反復回数 (0 = hard EM)
    em_mode: str = "sinkhorn"            # "hard" | "sinkhorn" | "dual_temp"
    alpha_mixup: float = 0.0             # ソフトターゲットと one-hot の混合比
    # 学習
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 0.1
    warmup_steps: int = 500
    max_steps: int = 10_000
    grad_clip: float = 1.0
    # 情報幾何的正則化
    use_modality_gap_reg: bool = False
    lambda_gap: float = 0.01            # ギャップ正則化係数
    # デバイス
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    use_openai: bool = True

    # テキストデータ
    text_vocab_size: int = 49408
    max_seq_len: int = 77
    text_embed_dim: int = 512
    # フォールバックMLP用 (open_clip不使用時のみ参照)
    in_dim: int = 3 * 224 * 224  # 画像: 150528 固定
# ─────────────────────────────────────────────────────────────
# 1. データセット
# ─────────────────────────────────────────────────────────────
class COCOCaptionDataset(Dataset):
    """
    MS-COCO Captions (2014/2017)
    -----------------------------
    CLIPの標準評価データセット。画像1枚に対してキャプション5本。
    ゼロショット分類・テキスト→画像検索の評価に使われる。

    取得: https://cocodataset.org/#download
      - train2017.zip      (18 GB)
      - annotations_trainval2017.zip (241 MB)
    """
    def __init__(
        self,
        image_dir: str,
        ann_file: str,
        image_transform=None,
        tokenizer=None,
        max_seq_len: int = 77,
    ):
        import json
        from pathlib import Path

        self.image_dir = Path(image_dir)
        self.transform = image_transform
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        with open(ann_file) as f:
            data = json.load(f)

        # image_id → file_name のマッピング
        id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
        # (image_path, caption) ペアを構築
        self.samples = [ (self.image_dir / id_to_file[ann["image_id"]], ann["caption"]) for ann in data["annotations"] ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image as PILImage

        img_path, caption = self.samples[idx]
        image = PILImage.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        if self.tokenizer is not None:
            tokens = self.tokenizer(
                caption,
                truncation=True,
                max_length=self.max_seq_len,
                padding="max_length",
                return_tensors="pt",
            )
            return image, tokens["input_ids"].squeeze(0)
        return image, caption

class CC3MDataset(Dataset):
    """
    Conceptual Captions 3M (CC3M)
    ------------------------------
    Web クロールで収集した 300 万枚の画像-テキストペア。
    CLIP 研究の標準的な学習・アブレーションデータセット。

    取得: https://ai.google.com/research/ConceptualCaptions/download

    LAION-400M / LAION-5B との比較:
      CC3M:     3 M  ペア, キュレーション済み (高品質・少量)
      CC12M:   12 M  ペア
      LAION:  400 M – 5 B ペア, 非キュレーション (大規模・ノイジー)

    EM 解釈でのポイント:
      ノイジーペアが多いほどソフト E-step の恩恵が大きい
      (one-hot だとノイズに過剰適合する)
    """

    def __init__(self, tsv_file: str, image_dir: str, transform=None, tokenizer=None):
        import csv
        from pathlib import Path

        self.image_dir = Path(image_dir)
        self.transform = transform
        self.tokenizer = tokenizer
        self.samples = []

        with open(tsv_file) as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                caption, url = row[0], row[1]
                fname = url.split("/")[-1]
                self.samples.append((self.image_dir / fname, caption))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image as PILImage

        img_path, caption = self.samples[idx]
        try:
            image = PILImage.open(img_path).convert("RGB")
        except Exception:
            image = PILImage.new("RGB", (224, 224))

        if self.transform is not None:
            image = self.transform(image)
        if self.tokenizer is not None:
            tokens = self.tokenizer(
                caption,
                truncation=True,
                max_length=77,
                padding="max_length",
                return_tensors="pt",
            )
            return image, tokens["input_ids"].squeeze(0)
        return image, caption

def get_demo_dataloader(cfg: EMCLIPConfig, n_samples: int = 2048):
    """
    動作確認用: ランダムなダミーデータでデータローダーを返す。
    実際の学習では COCOCaptionDataset / CC3MDataset に差し替える。
    """

    class _DummyDataset(Dataset):
        def __len__(self):
            return n_samples

        def __getitem__(self, _):
            image = torch.randn(3, 224, 224)
            text = torch.randint(0, 49408, (77,))
            return image, text

    return DataLoader(
        _DummyDataset(),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=cfg.device == "cuda",
        drop_last=True,
    )


# ─────────────────────────────────────────────────────────────
# 2. モデル
# ─────────────────────────────────────────────────────────────
class CLIPModel(nn.Module):
    """
    open_clip バックボーン + L2 正規化 + 温度スケーリング

    情報幾何的対応:
      f_I(x) / ||f_I(x)||  →  超球面 S^{d-1} 上の点
      f_T(y) / ||f_T(y)||  →  同じ超球面上の点
      コサイン類似度       →  球面測地線距離の近似
    """

    def __init__(self, cfg: EMCLIPConfig):
        super().__init__()
        self._use_open_clip = False
        if cfg.use_openai:
            try:
                import open_clip
                self.image_encoder, _, _ = open_clip.create_model_and_transforms(
                    cfg.image_model, pretrained="openai")
                self.text_encoder = self.image_encoder  # ViT では同一アーキテクチャ
                self._use_open_clip = True
            except ImportError:
                pass

        if not self._use_open_clip:
            self.image_encoder = self.mlp(3 * 224 * 224, cfg.embed_dim)  # 150528
            # Embedding → mean-pool → Linear
            # nn.Flatten で (N, 77, 512) → (N, 77*512=39424) にすると
            # Linear の重みが巨大になりサイズ不一致の温床になるため
            # mean-pool で (N, embed_dim) に落としてから射影する
            self._text_embed = nn.Embedding(cfg.text_vocab_size, cfg.text_embed_dim)
            self._text_proj = nn.Sequential(
                nn.Linear(cfg.text_embed_dim, 2048),
                nn.GELU(),
                nn.Linear(2048, cfg.embed_dim),
            )

        # 学習可能な逆温度 (log スケールで安定化)
        self.log_tau_M = nn.Parameter(torch.log(torch.tensor(cfg.tau_M)))

    @staticmethod
    def mlp(in_dim: int, out_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, out_dim),
        )

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_open_clip:
            z = self.image_encoder.encode_image(x)
        else:
            z = self.image_encoder(x)
        return F.normalize(z, dim=-1)

    def encode_text(self, t: torch.Tensor) -> torch.Tensor:
        if self._use_open_clip:
            z = self.image_encoder.encode_text(t.long())
        else:
            # (N, seq_len) → (N, seq_len, text_embed_dim) → mean-pool → (N, text_embed_dim)
            emb = self._text_embed(t.long())      # (N, seq_len, text_embed_dim)
            z = self._text_proj(emb.mean(dim=1))  # (N, embed_dim)
        return F.normalize(z, dim=-1)

    @property
    def tau_M(self) -> torch.Tensor:
        return self.log_tau_M.exp()

    def forward(self, images, texts):
        z_I = self.encode_image(images)   # (N, d)
        z_T = self.encode_text(texts)     # (N, d)
        return z_I, z_T


# ─────────────────────────────────────────────────────────────
# 3. EM コア：E-step・M-step
# ─────────────────────────────────────────────────────────────
class EMAlignment:
    """
    EM アルゴリズムのコア部分

    数学的背景:
    ----------
    標準 CLIP (hard EM):
      Q_ij = 1 if i == j else 0
      → one-hot ターゲット = 「完全な対応関係を仮定」

    Sinkhorn soft EM:
      Q ← doubly-stochastic(softmax(S / τ_E))
      → バッチ内の全ペアの相互類似度を考慮した ソフトターゲット

    2温度 EM (dual_temp):
      E-step: τ_E で責任行列 Q を生成 (情報幾何: e-射影)
      M-step: τ_M で損失を計算     (情報幾何: m-射影)
      τ_E > τ_M: 穏やかな E-step + 鋭い M-step
    """

    @staticmethod
    def e_step_hard(N: int, device: torch.device) -> torch.Tensor:
        """
        Hard EM: one-hot ターゲット (= 標準 CLIP の暗黙の E-step)

        情報幾何: 確率単体 Δ^{N-1} の頂点に配置 (m-平坦 M*_T の元素)
        """
        return torch.eye(N, device=device)

    @staticmethod
    def e_step_sinkhorn(
        logits: torch.Tensor,
        tau_E: float,
        n_iters: int = 3,
    ) -> torch.Tensor:
        """
        Doubly-stochastic soft EM (Sinkhorn iteration)

        アルゴリズム:
          1. R = exp(S / τ_E)          (N×N の非負行列)
          2. 行正規化 → R /= R.sum(1, keepdim=True)
          3. 列正規化 → R /= R.sum(0, keepdim=True)
          4. (2,3) を n_iters 回繰り返す

        Sinkhorn 収束: n_iters → ∞ で行・列和がともに 1/N に収束
          → 輸送多面体 U(1_N/N, 1_N/N) の元

        情報幾何的解釈:
          KL(均一分布 || Q) を制約として e-射影を実行。
          これは Bregman 射影の交互実行 = Dykstra アルゴリズム。
        """
        S = logits / tau_E
        # 数値安定化: 行最大値を引く
        S = S - S.max(dim=1, keepdim=True).values

        R = S.exp()
        for _ in range(n_iters):
            R = R / R.sum(dim=1, keepdim=True)   # 行正規化
            R = R / R.sum(dim=0, keepdim=True)   # 列正規化

        # N 倍してバッチサイズ不変のスケールに
        return R * R.shape[0]

    @staticmethod
    def m_step(
        logits: torch.Tensor,
        Q: torch.Tensor,
        tau_M: torch.Tensor,
    ) -> torch.Tensor:
        """
        M-step: ソフトターゲット Q による重み付きクロスエントロピー

        loss = -E_{(i,j)~Q} [log p_θ(j|i) + log p_θ(i|j)] / 2

        情報幾何:
          m-射影: Q の m-座標 (= 期待値) が固定され、
                 対数分配関数 ψ(θ) の極小点 θ* を求める。
          Amari の定理: これは M_I への m-射影に等価。

        実装詳細:
          logits / tau_M でスケールし、log_softmax を計算。
          Q との内積 = KL(Q || softmax) の最小化。
        """
        scaled_logits = logits / tau_M

        # 画像 → テキスト方向 (行方向 softmax)
        log_p_I = F.log_softmax(scaled_logits, dim=1)        # (N, N)
        # テキスト → 画像方向 (列方向 softmax)
        log_p_T = F.log_softmax(scaled_logits, dim=0)        # (N, N)

        # 期待値: -sum_{ij} Q_ij * log_p(j|i)
        loss_I2T = -(Q * log_p_I).sum(dim=1).mean()
        loss_T2I = -(Q.T * log_p_T).sum(dim=1).mean()

        return (loss_I2T + loss_T2I) / 2


# ─────────────────────────────────────────────────────────────
# 4. モダリティギャップ正則化
# ─────────────────────────────────────────────────────────────

def modality_gap_regularizer(
    z_I: torch.Tensor,
    z_T: torch.Tensor,
    fisher_metric: bool = False,
) -> torch.Tensor:
    """
    情報幾何的モダリティギャップ正則化

    命題（前回の定式化）:
      ||Δ||^2_G ≃ D_KL(p*_I || p*_T)

    実装:
      case 1 (fisher_metric=False):
        L_gap = ||mean(z_I) - mean(z_T)||^2  (ユークリッド近似)

      case 2 (fisher_metric=True):
        L_gap = D_JS(p*_I || p*_T)
        where p*_I, p*_T are modality-wise von Mises-Fisher distributions
        → Fisher 計量で測ったギャップ (Hellinger 距離の二乗)

    最小化するとギャップが縮小、最大化するとギャップが維持される。
    λ_gap > 0: ギャップを縮小 (アライメント優先)
    λ_gap < 0: ギャップを維持 (モダリティ固有性を保持)
    """
    mu_I = z_I.mean(dim=0)           # (d,)
    mu_T = z_T.mean(dim=0)           # (d,)

    if not fisher_metric:
        return (mu_I - mu_T).pow(2).sum()

    # Fisher 計量版: von Mises-Fisher の KL 近似
    # D_KL(vMF(mu_I) || vMF(mu_T)) ≈ kappa * (1 - mu_I . mu_T)
    # kappa = d/2 (大次元近似)
    kappa = z_I.shape[-1] / 2.0
    cos_sim = F.cosine_similarity(mu_I.unsqueeze(0), mu_T.unsqueeze(0))
    return kappa * (1.0 - cos_sim).squeeze()


# ─────────────────────────────────────────────────────────────
# 5. 評価: ゼロショット検索 (Recall@K)
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_recall_at_k(
    model: CLIPModel,
    dataloader: DataLoader,
    device: torch.device,
    k_vals: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """
    テキスト→画像検索の Recall@K を評価 (MS-COCO 5K テスト標準)

    アルゴリズム:
      1. 全画像・全テキストを埋め込む
      2. コサイン類似度行列 S = Z_I @ Z_T.T を計算
      3. 各テキストクエリに対し上位 K 件に正解画像が含まれるか判定
    """
    model.eval()
    all_z_I, all_z_T = [], []

    for images, texts in dataloader:
        images = images.to(device)
        texts = texts.to(device)
        z_I = model.encode_image(images)
        z_T = model.encode_text(texts)
        all_z_I.append(z_I.cpu())
        all_z_T.append(z_T.cpu())

    Z_I = torch.cat(all_z_I, dim=0)   # (N_total, d)
    Z_T = torch.cat(all_z_T, dim=0)

    # 類似度行列
    sim = Z_I @ Z_T.T                  # (N_total, N_total)
    N = Z_I.shape[0]
    ground_truth = torch.arange(N)

    results = {}
    for k in k_vals:
        top_k = sim.topk(k, dim=1).indices   # (N, k)
        correct = (top_k == ground_truth.unsqueeze(1)).any(dim=1)
        results[f"R@{k}"] = correct.float().mean().item() * 100.0

    return results


# ─────────────────────────────────────────────────────────────
# 6. 学習ループ
# ─────────────────────────────────────────────────────────────
class Trainer:
    """
    EM-CLIP 学習ループ

    EM の反復は各ミニバッチで行われる:
      E-step: バッチ内の類似度行列からソフトターゲット Q を計算
      M-step: Q を使ってエンコーダパラメータ θ を更新
      (θ の更新により次のバッチでの S が変化 → 真の EM に収束)

    注: 標準的な EM では E・M を完全収束まで交互反復するが、
    確率的 EM (sEM) ではバッチごとに 1 回ずつ交互に行う。
    本実装は sEM に対応する。
    """

    def __init__(self, model: CLIPModel, cfg: EMCLIPConfig):
        self.model = model.to(cfg.device)
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.em = EMAlignment()

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-6,
        )

        # Cosine decay + warmup スケジューラ
        def lr_lambda(step: int) -> float:
            if step < cfg.warmup_steps:
                return step / max(1, cfg.warmup_steps)
            progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lr_lambda
        )

        self.step = 0
        self.history: list[dict] = []

    def train_step(self, images: torch.Tensor, texts: torch.Tensor) -> dict[str, float]:
        images = images.to(self.device)
        texts = texts.to(self.device)

        self.model.train()
        self.optimizer.zero_grad()

        # ── フォワードパス ──────────────────────────────────
        z_I, z_T = self.model(images, texts)       # (N, d) × 2
        logits = z_I @ z_T.T                       # (N, N) コサイン類似度

        # ── E-step: ソフトターゲット Q の計算 ────────────────
        cfg = self.cfg
        N = logits.shape[0]

        with torch.no_grad():
            if cfg.em_mode == "hard":
                # 標準 CLIP: one-hot ターゲット
                Q = self.em.e_step_hard(N, self.device)
            elif cfg.em_mode == "sinkhorn":
                # Doubly-stochastic ソフトターゲット
                Q = self.em.e_step_sinkhorn(logits.detach(), cfg.tau_E, cfg.sinkhorn_iters )
            elif cfg.em_mode == "dual_temp":
                # 2温度: E は穏やか (τ_E 大)、M は鋭い (τ_M 小)
                Q = self.em.e_step_sinkhorn(logits.detach(), cfg.tau_E, cfg.sinkhorn_iters )

            # one-hot との混合 (α=0: 純ソフト, α=1: hard EM)
            if cfg.alpha_mixup > 0:
                Q_hard = self.em.e_step_hard(N, self.device)
                Q = (1 - cfg.alpha_mixup) * Q + cfg.alpha_mixup * Q_hard

        # ── M-step: 損失計算・バックプロパゲーション ─────────
        loss = self.em.m_step(logits, Q, self.model.tau_M)

        # 情報幾何的モダリティギャップ正則化
        if cfg.use_modality_gap_reg:
            gap_loss = modality_gap_regularizer(z_I, z_T, fisher_metric=True)
            loss = loss + cfg.lambda_gap * gap_loss
        else:
            gap_loss = torch.zeros(1)

        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1

        # ── ロギング ──────────────────────────────────────────
        with torch.no_grad():
            # Alignment: 正例ペアの平均コサイン類似度
            diag_sim = logits.diagonal().mean().item()
            # Uniformity: Wang & Isola (2020) 指標
            z_all = torch.cat([z_I, z_T], dim=0)
            pairwise = torch.pdist(z_all, p=2).pow(2)
            uniformity = pairwise.mul(-2).exp().mean().log().item()
            # モダリティギャップ大きさ
            mu_gap = (z_I.mean(0) - z_T.mean(0)).norm().item()

        info = {
            "loss": loss.item(),
            "gap_loss": gap_loss.item(),
            "alignment": diag_sim,
            "uniformity": uniformity,
            "modality_gap": mu_gap,
            "tau_M": self.model.tau_M.item(),
            "lr": self.scheduler.get_last_lr()[0],
        }
        self.history.append(info)
        return info

    def run(self, dataloader: DataLoader, eval_dataloader=None):
        print(f"Device: {self.device}, EM mode: {self.cfg.em_mode}")
        print(f"τ_E={self.cfg.tau_E:.3f}, τ_M(init)={self.cfg.tau_M:.3f}\n")

        t0 = time.time()
        for  (images, texts) in dataloader:
            if self.step >= self.cfg.max_steps:
                break

            info = self.train_step(images, texts)

            if self.step % 100 == 0:
                elapsed = time.time() - t0
                print(
                    f"[step {self.step:5d}] "
                    f"loss={info['loss']:.4f} | "
                    f"align={info['alignment']:.4f} | "
                    f"uniform={info['uniformity']:.4f} | "
                    f"gap={info['modality_gap']:.4f} | "
                    f"τ_M={info['tau_M']:.4f} | "
                    f"{elapsed:.0f}s"
                )
                t0 = time.time()

            if eval_dataloader is not None and self.step % 1000 == 0:
                metrics = evaluate_recall_at_k( self.model, eval_dataloader, self.device)
                print("  Eval:", {k: f"{v:.1f}%" for k, v in metrics.items()})

        print("Training complete.")

# ─────────────────────────────────────────────────────────────
# 7. アブレーション: 3モードの比較実験
# ─────────────────────────────────────────────────────────────
def ablation_em_modes(cfg_base: EMCLIPConfig, n_steps: int = 500):
    """
    hard / sinkhorn / dual_temp の 3 モードを同一初期値で比較する。

    期待される振る舞い:
      hard    : 速い収束、ノイジーデータで過剰適合リスク
      sinkhorn: やや遅い収束、モダリティギャップが小さい
      dual_temp: τ_E と τ_M の比率でトレードオフ制御
    """
    import copy

    results = {}
    modes = ["hard", "sinkhorn", "dual_temp"]

    torch.manual_seed(cfg_base.seed)
    # 共通初期パラメータ
    base_model = CLIPModel(cfg_base)

    for mode in modes:
        cfg = copy.deepcopy(cfg_base)
        cfg.em_mode = mode
        cfg.max_steps = n_steps

        model = CLIPModel(cfg)
        model.load_state_dict(base_model.state_dict())

        loader = get_demo_dataloader(cfg)
        trainer = Trainer(model, cfg)
        trainer.run(loader)

        final = trainer.history[-1]
        results[mode] = {
            "loss": final["loss"],
            "alignment": final["alignment"],
            "uniformity": final["uniformity"],
            "modality_gap": final["modality_gap"],
        }
        print(f"\n[{mode}] {results[mode]}")
    return results

def make_smoke_config(**overrides) -> EMCLIPConfig:
    """
    CUDA OOM を避けるための最小構成。
    GPU 2 GB 以下でも動作する。
    デフォルトは open_clip を使わないフォールバック MLP を使用。

    主な縮小点:
      embed_dim   512 → 64   (埋め込み次元)
      batch_size  256 → 8    (バッチサイズ: VRAM の主要因)
      max_steps 10000 → 10   (ステップ数: smoke test は通過確認のみ)
      warmup_steps 500 → 2
      text_embed_dim 512 → 64
      use_openai  True → False (ViT-B/32 をロードしない)
    """
    defaults = dict(
        embed_dim=64,
        text_embed_dim=64,
        batch_size=8,
        max_steps=10,
        warmup_steps=2,
        sinkhorn_iters=2,
        use_openai=False,
        use_modality_gap_reg=True,
        lambda_gap=0.01,
    )
    defaults.update(overrides)
    return EMCLIPConfig(**defaults)


def smoke_test() -> dict:
    """
    全 EM モード (hard / sinkhorn / dual_temp) を最小構成で通過確認する。
    forward → loss → backward が例外なく完了すれば合格。
    --test フラグで呼ばれる。

    確認項目:
      - CLIPModel の forward パスでサイズ不一致が起きないこと
      - EMAlignment の E-step / M-step が (N,N) 行列を正しく返すこと
      - Trainer.train_step が loss / alignment / uniformity を返すこと
      - ablation_em_modes が 3 モード分の結果を返すこと
    """
    import traceback

    cfg = make_smoke_config()
    torch.manual_seed(cfg.seed)
    print("=" * 50)
    print("Smoke test  (use_openai=False, batch=8, steps=10)")
    print(f"device={cfg.device}  embed_dim={cfg.embed_dim}")
    print("=" * 50)

    results = {}
    passed = 0

    # ── 1. forward パス ──────────────────────────────────────
    try:
        model = CLIPModel(cfg)
        images = torch.randn(cfg.batch_size, 3, 224, 224)
        texts  = torch.randint(0, cfg.text_vocab_size, (cfg.batch_size, cfg.max_seq_len))
        z_I, z_T = model(images.to(cfg.device), texts.to(cfg.device))
        logits = z_I @ z_T.T
        assert logits.shape == (cfg.batch_size, cfg.batch_size), \
            f"logits shape mismatch: {logits.shape}"
        print(f"[PASS] forward  z_I={tuple(z_I.shape)}  logits={tuple(logits.shape)}")
        passed += 1
    except Exception:
        print("[FAIL] forward"); traceback.print_exc()

    # ── 2. EMAlignment ──────────────────────────────────────
    try:
        em  = EMAlignment()
        N   = cfg.batch_size
        dev = torch.device(cfg.device)
        Q_hard = em.e_step_hard(N, dev)
        assert Q_hard.shape == (N, N)
        dummy_logits = torch.randn(N, N, device=dev)
        Q_sink = em.e_step_sinkhorn(dummy_logits, tau_E=0.25, n_iters=2)
        assert Q_sink.shape == (N, N)
        loss = em.m_step(dummy_logits, Q_sink, torch.tensor(0.07, device=dev))
        assert loss.ndim == 0, "m_step should return scalar"
        print(f"[PASS] EMAlignment  Q_sink={tuple(Q_sink.shape)}  loss={loss.item():.4f}")
        passed += 1
    except Exception:
        print("[FAIL] EMAlignment"); traceback.print_exc()

    # ── 3. Trainer.train_step (全モード) ─────────────────────
    for mode in ("hard", "sinkhorn", "dual_temp"):
        try:
            cfg_m = make_smoke_config(em_mode=mode)
            m     = CLIPModel(cfg_m)
            t     = Trainer(m, cfg_m)
            loader = get_demo_dataloader(cfg_m, n_samples=cfg_m.batch_size * 2)
            imgs, txts = next(iter(loader))
            info = t.train_step(imgs, txts)
            assert "loss" in info and math.isfinite(info["loss"]), \
                f"loss not finite: {info['loss']}"
            print(f"[PASS] train_step [{mode}]  loss={info['loss']:.4f}  "
                  f"align={info['alignment']:.4f}")
            results[mode] = info
            passed += 1
        except Exception:
            print(f"[FAIL] train_step [{mode}]"); traceback.print_exc()

    # ── 4. ablation (超短縮版) ───────────────────────────────
    try:
        abl_cfg = make_smoke_config()
        abl = ablation_em_modes(abl_cfg, n_steps=5)
        assert set(abl.keys()) == {"hard", "sinkhorn", "dual_temp"}
        print(f"[PASS] ablation_em_modes  keys={list(abl.keys())}")
        passed += 1
    except Exception:
        print("[FAIL] ablation_em_modes"); traceback.print_exc()

    total = 4 + 2   # forward + EMAlignment + 3 modes + ablation
    print("=" * 50)
    print(f"Smoke test complete: {passed}/{total} passed")
    print("=" * 50)
    return results


def main(args):
    if args.test:
        # --test: CUDA OOM を回避した最小構成で smoke test のみ実行
        return smoke_test()

    cfg = EMCLIPConfig(
        tau_M=0.07,
        tau_E=0.25,
        sinkhorn_iters=3,
        em_mode="sinkhorn",
        use_modality_gap_reg=True,
        lambda_gap=0.01,
        batch_size=128,
        max_steps=2000,
    )

    torch.manual_seed(cfg.seed)
    model = CLIPModel(cfg)
    loader = get_demo_dataloader(cfg)

    trainer = Trainer(model, cfg)
    trainer.run(loader)

    print("\n===== Ablation: EM modes =====")
    return ablation_em_modes(cfg, n_steps=300)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="CLIP as em-algorithm  ")
    p.add_argument("--data_root",  type=str, default="./dataset")
    p.add_argument("--out_prefix", type=str, default="./result")
    p.add_argument("--test", action="store_true",
                   help="smoke test: 最小パラメータで全パスを通過確認 (CUDA OOM 回避)")
    args = p.parse_args()
    import os; os.makedirs(args.out_prefix, exist_ok=True)
    with open(f"{args.out_prefix}/result.log", "w") as fpw:
        print(main(args), file=fpw)

