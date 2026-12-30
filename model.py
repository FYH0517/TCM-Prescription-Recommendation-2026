"""ID＋名称（＋可选 ETCM 性味归经）拼接，症状和药品分别经过两层全连接后做内积。"""
from torch import cat, nn
from torch.nn import functional as F


class HerbRecommender(nn.Module):
    def __init__(self, symptom_names, herb_names, dim=32,
                 herb_domain=None, n_tags=0, domain_dim=32):
        super().__init__()
        self.symptom_embedding = nn.Embedding(len(symptom_names) + 1, dim, padding_idx=0)
        self.herb_embedding = nn.Embedding(len(herb_names), dim)
        self.register_buffer('symptom_names', F.pad(symptom_names, (0, 0, 1, 0)))
        self.register_buffer('herb_names', herb_names)

        # 可选的 ETCM 性味归经知识: 每味药一组标签 ID -> 均值池化 -> domain_dim 向量
        self.use_domain = herb_domain is not None
        if self.use_domain:
            self.register_buffer('herb_domain', herb_domain)
            self.domain_embedding = nn.Embedding(n_tags + 1, domain_dim, padding_idx=0)
        domain_vec_dim = domain_dim if self.use_domain else 0

        self.symptom_tower = nn.Sequential(
            nn.Linear(dim + symptom_names.shape[1], 32),
            nn.ReLU(),
            nn.Linear(32, dim),
        )
        self.herb_tower = nn.Sequential(
            nn.Linear(dim + herb_names.shape[1] + domain_vec_dim, 32),
            nn.ReLU(),
            nn.Linear(32, dim),
        )

    def _herb_features(self):
        base = cat((self.herb_embedding.weight, self.herb_names), dim=-1)
        if not self.use_domain:
            return base
        tag_emb = self.domain_embedding(self.herb_domain)      # [n_herb, max_tags, domain_dim]
        mask = self.herb_domain.ne(0).unsqueeze(-1)            # [n_herb, max_tags, 1]
        pooled = (tag_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return cat((base, pooled), dim=-1)

    def forward(self, symptoms):
        mask = symptoms.ne(0).unsqueeze(-1)
        symptom_vectors = cat((self.symptom_embedding(symptoms), self.symptom_names[symptoms]), dim=-1)
        pooled = (symptom_vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        prescription_vectors = self.symptom_tower(pooled)
        herb_vectors = self.herb_tower(self._herb_features())
        return prescription_vectors @ herb_vectors.T
