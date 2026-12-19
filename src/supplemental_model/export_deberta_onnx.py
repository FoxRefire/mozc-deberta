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

"""Export ku-nlp/deberta-v2-tiny-japanese masked-LM scorer to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
from torch import nn
from transformers import AutoModelForMaskedLM
from transformers import AutoTokenizer


class DebertaMlmScorer(nn.Module):

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.model = model

  def forward(self, input_ids: torch.Tensor,
              attention_mask: torch.Tensor) -> torch.Tensor:
    return self.model(
        input_ids=input_ids, attention_mask=attention_mask).logits


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--model_dir",
      default=str(Path.home() / ".mozc" / "deberta-v2-tiny-japanese"))
  parser.add_argument("--output", default="")
  args = parser.parse_args()

  model_dir = Path(args.model_dir)
  output = Path(args.output) if args.output else model_dir / "model.onnx"

  tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
  model = AutoModelForMaskedLM.from_pretrained(
      str(model_dir), dtype=torch.float32)
  model.float()
  model.eval()
  scorer = DebertaMlmScorer(model)
  scorer.eval()

  encoded = tokenizer("橋 を 渡る", return_tensors="pt")
  batch = torch.export.Dim("batch")
  sequence = torch.export.Dim("sequence")
  # The legacy tracer freezes DeBERTa v2 relative-position shapes, so the
  # dynamo exporter is required for correct logits.
  torch.onnx.export(
      scorer,
      (encoded["input_ids"], encoded["attention_mask"]),
      str(output),
      input_names=["input_ids", "attention_mask"],
      output_names=["logits"],
      dynamic_shapes={
          "input_ids": {
              0: batch,
              1: sequence
          },
          "attention_mask": {
              0: batch,
              1: sequence
          },
      },
      opset_version=18,
      dynamo=True,
  )
  loaded = onnx.load(str(output), load_external_data=True)
  onnx.save(loaded, str(output), save_as_external_data=False)
  external = Path(str(output) + ".data")
  if external.exists():
    external.unlink()
  print(f"Wrote {output}")


if __name__ == "__main__":
  main()
