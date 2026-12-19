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

#include "rewriter/deberta_reranker_rewriter.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace {

constexpr int kMaxRerankCandidates = 8;
constexpr int kRerankPasses = 2;
constexpr float kCostWeight = 5000.0f;

std::string HistoryText(const converter::Segments& segments) {
  std::string text;
  for (const converter::Segment& segment : segments.history_segments()) {
    if (segment.candidates_size() > 0) {
      absl::StrAppend(&text, segment.candidate(0).value);
    }
  }
  return text;
}

std::string SegmentContextValue(const converter::Segment& segment) {
  if (segment.candidates_size() == 0) {
    return "";
  }
  const std::string& top = segment.candidate(0).value;
  if (!Util::IsScriptType(top, Util::HIRAGANA)) {
    return top;
  }
  // Prefer a kanji/katakana neighbor so hiragana tops do not wash out context.
  for (size_t i = 1; i < segment.candidates_size(); ++i) {
    const std::string& value = segment.candidate(i).value;
    if (!Util::IsScriptType(value, Util::HIRAGANA)) {
      return value;
    }
  }
  return top;
}

bool ShouldSkipSegment(const converter::Segment& segment) {
  if (segment.candidates_size() < 2) {
    return true;
  }
  const converter::Candidate& top = segment.candidate(0);
  return (top.attributes & converter::Attribute::USER_DICTIONARY) ||
         (top.attributes & converter::Attribute::COMMAND_CANDIDATE);
}

}  // namespace

int DebertaRerankerRewriter::capability(
    const ConversionRequest& request) const {
  return RewriterInterface::CONVERSION;
}

bool DebertaRerankerRewriter::Rewrite(const ConversionRequest& request,
                                      converter::Segments* segments) const {
  DebertaScorer& scorer = DebertaScorer::GetDefault();
  if (!scorer.IsAvailable() || segments == nullptr ||
      segments->conversion_segments_size() == 0) {
    return false;
  }

  const std::string history = HistoryText(*segments);
  bool modified = false;

  std::vector<std::vector<int>> original_costs(
      segments->conversion_segments_size());
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    const converter::Segment& segment = segments->conversion_segment(i);
    const int candidate_count = std::min(
        static_cast<int>(segment.candidates_size()), kMaxRerankCandidates);
    original_costs[i].reserve(candidate_count);
    for (int k = 0; k < candidate_count; ++k) {
      original_costs[i].push_back(segment.candidate(k).cost);
    }
  }

  auto build_context = [&](size_t index, std::string* left, std::string* right) {
    *left = history;
    for (size_t j = 0; j < index; ++j) {
      absl::StrAppend(left, SegmentContextValue(segments->conversion_segment(j)));
    }
    right->clear();
    for (size_t j = index + 1; j < segments->conversion_segments_size(); ++j) {
      absl::StrAppend(right,
                      SegmentContextValue(segments->conversion_segment(j)));
    }
  };

  for (int pass = 0; pass < kRerankPasses; ++pass) {
    for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
      converter::Segment* segment = segments->mutable_conversion_segment(i);
      if (ShouldSkipSegment(*segment) || original_costs[i].empty()) {
        continue;
      }

      std::string left;
      std::string right;
      build_context(i, &left, &right);

      const int candidate_count = static_cast<int>(original_costs[i].size());
      std::vector<std::pair<float, int>> ranked;
      ranked.reserve(candidate_count);
      bool scored_any = false;
      for (int k = 0; k < candidate_count; ++k) {
        const converter::Candidate& candidate = segment->candidate(k);
        const std::string text = absl::StrCat(left, candidate.value, right);
        const std::optional<float> score = scorer.Score(text);
        float combined = static_cast<float>(-original_costs[i][k]);
        if (score.has_value()) {
          combined = kCostWeight * (*score) -
                     static_cast<float>(original_costs[i][k]);
          scored_any = true;
        }
        ranked.emplace_back(combined, k);
      }
      if (!scored_any) {
        continue;
      }

      std::stable_sort(ranked.begin(), ranked.end(),
                       [](const std::pair<float, int>& lhs,
                          const std::pair<float, int>& rhs) {
                         if (lhs.first != rhs.first) {
                           return lhs.first > rhs.first;
                         }
                         return lhs.second < rhs.second;
                       });

      std::vector<int> current_order(candidate_count);
      for (int k = 0; k < candidate_count; ++k) {
        current_order[k] = k;
      }
      for (int new_index = 0; new_index < candidate_count; ++new_index) {
        const int original_index = ranked[new_index].second;
        const auto it =
            std::find(current_order.begin() + new_index, current_order.end(),
                      original_index);
        const int current_index = static_cast<int>(it - current_order.begin());
        if (current_index != new_index) {
          segment->move_candidate(current_index, new_index);
          const int moved = current_order[current_index];
          current_order.erase(current_order.begin() + current_index);
          current_order.insert(current_order.begin() + new_index, moved);
          const int moved_cost = original_costs[i][current_index];
          original_costs[i].erase(original_costs[i].begin() + current_index);
          original_costs[i].insert(original_costs[i].begin() + new_index,
                                   moved_cost);
          modified = true;
        }
      }
    }
  }

  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (ShouldSkipSegment(*segment) || original_costs[i].empty()) {
      continue;
    }
    std::string left;
    std::string right;
    build_context(i, &left, &right);
    for (int k = 0; k < static_cast<int>(original_costs[i].size()); ++k) {
      converter::Candidate* candidate = segment->mutable_candidate(k);
      const std::string text = absl::StrCat(left, candidate->value, right);
      const std::optional<float> score = scorer.Score(text);
      if (!score.has_value()) {
        continue;
      }
      candidate->cost =
          original_costs[i][k] -
          static_cast<int>(std::lround(kCostWeight * (*score + 1.0f)));
      candidate->attributes |= converter::Attribute::SUPPLEMENTAL_MODEL;
      modified = true;
    }
  }

  return modified;
}

}  // namespace mozc
