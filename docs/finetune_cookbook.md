# Fine-tuning strategies

GraviBERTFlow fine-tuning starts from a pretrained encoder (`feature_extractor`, `projection`,
`transformer_encoder`, positional encoding) and a randomly initialised conditioning network and
flow head. Three strategies are implemented. Each is selected with keys in
`wandb.hyperparameters` of a training config and needs `dataset.pretrained: true` with
`dataset.pretrained_model_path` pointing to a `best_pretrained_weights.pth`.

```bash
cd parameter_inference
python main.py --config configurations/config_log_pretrained_ema.json         # full fine-tuning
python main.py --config configurations/config_log_pretrained_ema_difflr.json  # lower encoder LR
python main.py --config configurations/config_log_pretrained_ema_freeze.json  # frozen encoder
```

## Implemented strategies

| Strategy | Config keys | What happens |
|---|---|---|
| Full fine-tuning (default) | none (`encoder_lr_factor: 1.0`, `freeze_encoder: false`) | All parameters train with the same learning rate `lr`. |
| Differential learning rate | `encoder_lr_factor: 0.1` | Two optimizer parameter groups: the encoder at `lr * encoder_lr_factor`, everything else (flow head, conditioning network, `cls_token`) at `lr`. |
| Frozen encoder | `freeze_encoder: true` | Encoder parameters and `cls_token` get `requires_grad=False` and are left out of the optimizer; the encoder's BatchNorm layers stay in `eval()` mode, so their running statistics do not change. Only the conditioning network and the flow head train. |

```json
"wandb": {
  "hyperparameters": {
    "encoder_lr_factor": 0.1,
    "freeze_encoder": false
  }
}
```

The configurations in `configurations/` follow the naming `*_pretrained_<method>.json` (full),
`*_difflr.json` (`encoder_lr_factor: 0.1`) and `*_freeze.json` (`freeze_encoder: true`) for each
pretraining method (`ema`, `mae`, `contrastive`, `snr10`).

## Notes

- If both `freeze_encoder` and `encoder_lr_factor` are set, the freeze wins and a warning is printed.
- `bn_recalibration_batches: N` (frozen encoder only) runs N training batches through the encoder
  in `train()` mode without gradients before freezing, so the BatchNorm statistics come from the
  fine-tuning data instead of the masked pretraining inputs.
- The cosine schedule (`CosineWithWarmup`) multiplies every parameter group by the same factor, so
  with a differential learning rate both groups warm up and decay together, each from its own
  starting value towards zero. (`min_lr_ratio` appears in the configs but is not read by the
  scheduler.)
- Gradient clipping is controlled by `max_grad_norm` (default 5.0; `0` or `null` disables it).
- `--resume` restores the optimizer with its parameter groups from `last_checkpoint.pth`; keep the
  same strategy keys when resuming.
- `cls_token` is part of the saved pretrained weights only for contrastive pretraining; for the
  other methods it starts from random initialisation.

## Not implemented

These are common alternatives that would need code changes in `main.py` / `trainer/trainer.py`:

- **Staged fine-tuning**: train with a frozen encoder for the first K epochs, then unfreeze with a
  differential learning rate (rebuild the optimizer and scheduler at epoch K).
- **Layer-wise learning-rate decay**: one parameter group per Transformer layer and CNN block, with
  the learning rate decaying geometrically from the head towards the input.
- **Gradual unfreezing**: unfreeze the head, then the Transformer, the projection and finally the
  CNN on a fixed epoch schedule.

---

*Written by Claude Code.*
