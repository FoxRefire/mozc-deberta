// Copyright 2010-2021, Google Inc.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//     * Neither the name of Google Inc. nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "sentencepiece_processor.h"

namespace sentencepiece {
namespace {

const std::string kEmptyPiece;

util::Status UnavailableStatus() {
  return util::Status(util::StatusCode::kUnavailable,
                      "SentencePiece is not available in this build");
}

}  // namespace

SentencePieceProcessor::SentencePieceProcessor() = default;

SentencePieceProcessor::~SentencePieceProcessor() = default;

util::Status SentencePieceProcessor::Load(std::string_view filename) {
  (void)filename;
  return UnavailableStatus();
}

util::Status SentencePieceProcessor::Encode(
    std::string_view input, std::vector<std::string>* pieces) const {
  (void)input;
  if (pieces != nullptr) {
    pieces->clear();
  }
  return UnavailableStatus();
}

util::Status SentencePieceProcessor::Encode(std::string_view input,
                                            std::vector<int>* ids) const {
  (void)input;
  if (ids != nullptr) {
    ids->clear();
  }
  return UnavailableStatus();
}

int SentencePieceProcessor::PieceToId(std::string_view piece) const {
  (void)piece;
  return 0;
}

const std::string& SentencePieceProcessor::IdToPiece(int id) const {
  (void)id;
  return kEmptyPiece;
}

int SentencePieceProcessor::GetPieceSize() const { return 0; }

int SentencePieceProcessor::unk_id() const { return 0; }

}  // namespace sentencepiece
