import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoConfig,
    AutoModel,
    BertConfig,
    BertModel,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.modeling_outputs import SequenceClassifierOutput

MAX_LENGTH = 256
DEFAULT_PAD_TOKEN_ID = 0


def collate_fn(batch):
    pad_id = DEFAULT_PAD_TOKEN_ID
    seqs = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
    input_ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
    attention_mask = (input_ids != pad_id).long()

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if "labels" in batch[0] and batch[0]["labels"] is not None:
        out["labels"] = torch.tensor([int(x["labels"]) for x in batch], dtype=torch.long)
    return out


def tokenizes(examples, tokenizer):
    if isinstance(examples, str):
        if " [CLS] " in examples:
            premise, hypothesis = examples.split(" [CLS] ", 1)
            return tokenizer(
                premise,
                hypothesis,
                truncation=True,
                max_length=MAX_LENGTH,
                padding=False,
            )
        return tokenizer(
            examples,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

    # Support batched list of strings
    premises, hypotheses = [], []
    has_pairs = True
    for text in examples:
        if " [CLS] " in text:
            p, h = text.split(" [CLS] ", 1)
            premises.append(p)
            hypotheses.append(h)
        else:
            has_pairs = False
            break

    if has_pairs:
        return tokenizer(
            premises,
            hypotheses,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )
    return tokenizer(
        list(examples),
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )


class NLIConfig(PretrainedConfig):
    model_type = "NLI"

    def __init__(
        self,
        vocab_size=30522,
        hidden_size=384,
        nclass=3,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=1536,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        sep_token_id=102,
        classifier_dropout=0.2,
        label_smoothing=0.05,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.nclass = nclass
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.sep_token_id = sep_token_id
        self.classifier_dropout = classifier_dropout
        self.label_smoothing = label_smoothing

    @classmethod
    def from_backbone(cls, backbone_name, nclass=3, **overrides):
        src = AutoConfig.from_pretrained(backbone_name)
        params = dict(
            vocab_size=src.vocab_size,
            hidden_size=src.hidden_size,
            nclass=nclass,
            num_hidden_layers=src.num_hidden_layers,
            num_attention_heads=src.num_attention_heads,
            intermediate_size=src.intermediate_size,
            hidden_act=src.hidden_act,
            hidden_dropout_prob=src.hidden_dropout_prob,
            attention_probs_dropout_prob=src.attention_probs_dropout_prob,
            max_position_embeddings=src.max_position_embeddings,
            type_vocab_size=src.type_vocab_size,
            initializer_range=src.initializer_range,
            layer_norm_eps=src.layer_norm_eps,
            pad_token_id=src.pad_token_id if src.pad_token_id is not None else 0,
            sep_token_id=getattr(src, "sep_token_id", None) or 102,
        )
        params.update(overrides)
        return cls(**params)


class NLI(PreTrainedModel):
    config_class = NLIConfig

    def __init__(self, config):
        super().__init__(config)
        self.config = config

        bert_config = BertConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            hidden_dropout_prob=config.hidden_dropout_prob,
            attention_probs_dropout_prob=config.attention_probs_dropout_prob,
            max_position_embeddings=config.max_position_embeddings,
            type_vocab_size=config.type_vocab_size,
            initializer_range=config.initializer_range,
            layer_norm_eps=config.layer_norm_eps,
            pad_token_id=config.pad_token_id,
        )
        self.encoder = BertModel(bert_config, add_pooling_layer=False)

        feat_dim = config.hidden_size * 2  # concat([CLS], mean_pool)
        self.norm = nn.LayerNorm(feat_dim)
        self.dropouts = nn.ModuleList(
            [nn.Dropout(config.classifier_dropout) for _ in range(5)]
        )
        self.classifier = nn.Linear(feat_dim, config.nclass)
        self.loss_fct = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def load_backbone_weights(self, backbone_name):
        pretrained = AutoModel.from_pretrained(backbone_name)
        missing, unexpected = self.encoder.load_state_dict(
            pretrained.state_dict(), strict=False
        )
        print(
            f"Loaded backbone '{backbone_name}' | "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )

    def _build_token_type_ids(self, input_ids, attention_mask):
        is_sep = (input_ids == self.config.sep_token_id).long()
        cumsum_sep = is_sep.cumsum(dim=1)
        shifted = torch.zeros_like(cumsum_sep)
        shifted[:, 1:] = cumsum_sep[:, :-1]
        return ((shifted == 1) & (attention_mask == 1)).long()

    def forward(
        self,
        input_ids,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs,
    ):
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()
        if token_type_ids is None:
            token_type_ids = self._build_token_type_ids(input_ids, attention_mask)

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        hidden = outputs.last_hidden_state  # (B, L, H)

        cls_repr = hidden[:, 0, :]
        mask = attention_mask.unsqueeze(-1).type_as(hidden)
        mean_repr = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        feat = self.norm(torch.cat([cls_repr, mean_repr], dim=-1))
        logits = sum(self.classifier(drop(feat)) for drop in self.dropouts) / len(
            self.dropouts
        )

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)
