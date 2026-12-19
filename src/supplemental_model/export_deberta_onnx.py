#!/usr/bin/env python3
# Copyright 2010-2026, Google Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
#     * Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following disclaimer
# in the documentation and/or other materials provided with the
# distribution.
#     * Neither the name of Google Inc. nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Export ku-nlp/deberta-v3-base-japanese RTD scorer to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoTokenizer
from transformers import DebertaV2Model


class RtdHead(nn.Module):
  """ELECTRA-style replaced-token-detection head used by DeBERTa v3."""

  def __init__(self) -> None:
    super().__init__()
    self.dense = nn.Linear(768, 768)
    self.act = nn.GELU()
    self.layer_norm = nn.LayerNorm(768)
    self.classifier = nn.Linear(768, 1)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.layer_norm(self.act(self.dense(hidden_states)))
    return self.classifier(hidden_states).squeeze(-1)


class DebertaRtdScorer(nn.Module):

  def __init__(self, encoder: DebertaV2Model, head: RtdHead) -> None:
    super().__init__()
    self.encoder = encoder
    self.head = head

  def forward(self, input_ids: torch.Tensor,
              attention_mask: torch.Tensor) -> torch.Tensor:
    hidden_states = self.encoder(
        input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    return self.head(hidden_states)


def LoadHead(model_dir: Path) -> RtdHead:
  weights = load_file(str(model_dir / "model.safetensors"))
  head = RtdHead()
  head.dense.weight.data.copy_(weights["mask_predictions.dense.weight"].float())
  head.dense.bias.data.copy_(weights["mask_predictions.dense.bias"].float())
  head.layer_norm.weight.data.copy_(
      weights["mask_predictions.LayerNorm.weight"].float())
  head.layer_norm.bias.data.copy_(
      weights["mask_predictions.LayerNorm.bias"].float())
  head.classifier.weight.data.copy_(
      weights["mask_predictions.classifier.weight"].float())
  head.classifier.bias.data.copy_(
      weights["mask_predictions.classifier.bias"].float())
  return head


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--model_dir",
      default=str(Path.home() / ".mozc" / "deberta-v3-base-japanese"))
  parser.add_argument("--output", default="")
  args = parser.parse_args()

  model_dir = Path(args.model_dir)
  output = Path(args.output) if args.output else model_dir / "model.onnx"

  tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
  encoder = DebertaV2Model.from_pretrained(str(model_dir), dtype=torch.float32)
  encoder.float()
  encoder.eval()
  head = LoadHead(model_dir)
  head.eval()
  scorer = DebertaRtdScorer(encoder, head)
  scorer.eval()

  encoded = tokenizer("橋を渡る", return_tensors="pt")
  torch.onnx.export(
      scorer,
      (encoded["input_ids"], encoded["attention_mask"]),
      str(output),
      input_names=["input_ids", "attention_mask"],
      output_names=["logits"],
      dynamic_axes={
          "input_ids": {
              0: "batch",
              1: "sequence"
          },
          "attention_mask": {
              0: "batch",
              1: "sequence"
          },
          "logits": {
              0: "batch",
              1: "sequence"
          },
      },
      opset_version=17,
      dynamo=False,
  )
  print(f"Wrote {output}")


if __name__ == "__main__":
  main()
