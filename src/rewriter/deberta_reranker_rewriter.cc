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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace {

constexpr int kMaxCandidatesPerSegment = 8;
constexpr int kFullEnumerationLimit = 27;
constexpr int kBeamWidth = 8;
constexpr int kMaxCostGap = 5000;
constexpr float kRepeatPenalty = 0.15f;
constexpr float kCostDivisor = 12000.0f;

bool IsExplicitConversion(const ConversionRequest& request) {
  return request.request_type() == ConversionRequest::CONVERSION &&
         !request.options().skip_slow_rewriters &&
         !request.options().used_in_predictor_realtime_conversion;
}

std::string HistoryText(const converter::Segments& segments) {
  std::string text;
  for (const converter::Segment& segment : segments.history_segments()) {
    if (segment.candidates_size() > 0) {
      absl::StrAppend(&text, segment.candidate(0).value);
    }
  }
  return text;
}

std::string ContentValue(const converter::Candidate& candidate) {
  if (!candidate.content_value.empty()) {
    return candidate.content_value;
  }
  return candidate.value;
}

bool HasKanji(absl::string_view text) {
  return Util::ContainsScriptType(text, Util::KANJI);
}

bool ShouldSkipSegment(const converter::Segment& segment) {
  if (segment.candidates_size() == 0) {
    return true;
  }
  const converter::Candidate& top = segment.candidate(0);
  return (top.attributes & converter::Attribute::USER_DICTIONARY) ||
         (top.attributes & converter::Attribute::COMMAND_CANDIDATE);
}

int RepeatCount(absl::Span<const std::string> contents) {
  absl::flat_hash_map<std::string, int> counts;
  int repeats = 0;
  for (const std::string& content : contents) {
    if (content.empty()) {
      continue;
    }
    const int next = ++counts[content];
    if (next > 1) {
      ++repeats;
    }
  }
  return repeats;
}

void MoveCandidateToFront(converter::Segment* segment, int index) {
  if (index > 0) {
    segment->move_candidate(index, 0);
  }
}

float CombinedScore(float model_score, int repeats, int cost) {
  return model_score - kRepeatPenalty * static_cast<float>(repeats) -
         static_cast<float>(cost) / kCostDivisor;
}

std::vector<int> BeamSearchBestPath(
    const converter::Segments& segments,
    const std::vector<std::vector<int>>& choices, absl::string_view history,
    DebertaScorer& scorer) {
  struct Item {
    std::vector<int> path;
    std::string sentence;
    std::vector<std::string> contents;
    int cost = 0;
  };

  std::vector<Item> beam(1);
  beam[0].sentence = std::string(history);
  for (size_t i = 0; i < choices.size(); ++i) {
    std::vector<Item> expanded;
    std::vector<std::string> texts;
    expanded.reserve(beam.size() * choices[i].size());
    texts.reserve(beam.size() * choices[i].size());
    for (const Item& item : beam) {
      for (const int choice : choices[i]) {
        const converter::Candidate& candidate =
            segments.conversion_segment(i).candidate(choice);
        Item next = item;
        next.path.push_back(choice);
        absl::StrAppend(&next.sentence, candidate.value);
        next.contents.push_back(ContentValue(candidate));
        next.cost += candidate.cost;
        texts.push_back(next.sentence);
        expanded.push_back(std::move(next));
      }
    }

    const std::vector<std::optional<float>> scores = scorer.ScoreBatch(texts);
    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(expanded.size());
    for (size_t n = 0; n < expanded.size(); ++n) {
      if (!scores[n].has_value()) {
        continue;
      }
      ranked.emplace_back(
          CombinedScore(*scores[n], RepeatCount(expanded[n].contents),
                        expanded[n].cost),
          static_cast<int>(n));
    }
    if (ranked.empty()) {
      return {};
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                return a.first > b.first;
              });
    const size_t keep =
        std::min(ranked.size(), static_cast<size_t>(kBeamWidth));
    std::vector<Item> next_beam;
    next_beam.reserve(keep);
    for (size_t k = 0; k < keep; ++k) {
      next_beam.push_back(std::move(expanded[ranked[k].second]));
    }
    beam = std::move(next_beam);
  }
  return beam.front().path;
}

}  // namespace

int DebertaRerankerRewriter::capability(
    const ConversionRequest& request) const {
  if (!IsExplicitConversion(request)) {
    return RewriterInterface::NOT_AVAILABLE;
  }
  return RewriterInterface::CONVERSION;
}

bool DebertaRerankerRewriter::Rewrite(const ConversionRequest& request,
                                      converter::Segments* segments) const {
  if (!IsExplicitConversion(request) || segments == nullptr ||
      segments->conversion_segments_size() == 0) {
    return false;
  }
  // Isolated RTD scores are unreliable for short homophones such as はし/ほん.
  // Keep Mozc ranking unless the sentence has enough context to rescore.
  if (segments->conversion_segments_size() == 1) {
    return false;
  }

  DebertaScorer& scorer = DebertaScorer::GetDefault();
  if (!scorer.EnsureLoaded()) {
    return false;
  }

  const size_t segment_count = segments->conversion_segments_size();
  std::vector<std::vector<int>> choices(segment_count);
  size_t path_count = 1;
  for (size_t i = 0; i < segment_count; ++i) {
    const converter::Segment& segment = segments->conversion_segment(i);
    choices[i].clear();
    if (ShouldSkipSegment(segment)) {
      choices[i].push_back(0);
    } else {
      int best_cost = segment.candidate(0).cost;
      for (size_t k = 1; k < segment.candidates_size(); ++k) {
        best_cost = std::min(best_cost, segment.candidate(k).cost);
      }
      const bool top_has_kanji = HasKanji(segment.candidate(0).value);
      absl::flat_hash_set<std::string> seen_values;
      for (int k = 0; k < static_cast<int>(segment.candidates_size()) &&
                      static_cast<int>(choices[i].size()) <
                          kMaxCandidatesPerSegment;
           ++k) {
        const converter::Candidate& candidate = segment.candidate(k);
        if (candidate.cost > best_cost + kMaxCostGap) {
          continue;
        }
        // Keep kana/emoji/arabic-number variants out of the expensive rerank.
        if (k > 0 && top_has_kanji && !HasKanji(candidate.value)) {
          continue;
        }
        if (k > 0 && top_has_kanji &&
            Util::ContainsScriptType(candidate.value, Util::NUMBER)) {
          continue;
        }
        if (!seen_values.insert(candidate.value).second) {
          continue;
        }
        choices[i].push_back(k);
      }
      if (choices[i].empty()) {
        choices[i].push_back(0);
      }
    }
    path_count *= choices[i].size();
  }

  const std::string history = HistoryText(*segments);
  std::vector<int> best_path;
  if (path_count > kFullEnumerationLimit) {
    best_path = BeamSearchBestPath(*segments, choices, history, scorer);
    if (best_path.size() != segment_count) {
      return false;
    }
  } else {
    std::vector<std::vector<int>> paths;
    std::vector<int> current(segment_count, 0);
    auto emit_paths = [&](auto&& self, size_t index) -> void {
      if (index == segment_count) {
        paths.push_back(current);
        return;
      }
      for (const int choice : choices[index]) {
        current[index] = choice;
        self(self, index + 1);
      }
    };
    emit_paths(emit_paths, 0);
    if (paths.empty()) {
      return false;
    }

    std::vector<std::string> sentences;
    sentences.reserve(paths.size());
    std::vector<int> path_costs(paths.size(), 0);
    std::vector<int> path_repeats(paths.size(), 0);
    for (size_t p = 0; p < paths.size(); ++p) {
      std::string sentence = history;
      std::vector<std::string> contents;
      contents.reserve(segment_count);
      for (size_t i = 0; i < segment_count; ++i) {
        const converter::Candidate& candidate =
            segments->conversion_segment(i).candidate(paths[p][i]);
        absl::StrAppend(&sentence, candidate.value);
        path_costs[p] += candidate.cost;
        contents.push_back(ContentValue(candidate));
      }
      sentences.push_back(std::move(sentence));
      path_repeats[p] = RepeatCount(contents);
    }

    const std::vector<std::optional<float>> scores = scorer.ScoreBatch(sentences);
    float best_combined = -1.0e9f;
    int best_index = 0;
    bool scored_any = false;
    for (size_t p = 0; p < paths.size(); ++p) {
      if (!scores[p].has_value()) {
        continue;
      }
      const float combined =
          CombinedScore(*scores[p], path_repeats[p], path_costs[p]);
      if (!scored_any || combined > best_combined) {
        best_combined = combined;
        best_index = static_cast<int>(p);
      }
      scored_any = true;
    }
    if (!scored_any) {
      return false;
    }
    best_path = paths[best_index];
  }

  for (size_t i = 0; i < segment_count; ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (best_path[i] != 0) {
      MoveCandidateToFront(segment, best_path[i]);
    }
  }
  for (size_t i = 0; i < segment_count; ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    converter::Candidate* top = segment->mutable_candidate(0);
    top->attributes |= converter::Attribute::SUPPLEMENTAL_MODEL;
    // Keep later rewriters from restoring the Mozc 1-best by cost.
    if (segment->candidates_size() > 1) {
      top->cost = std::min(top->cost, segment->candidate(1).cost - 1);
    }
  }
  return true;
}

}  // namespace mozc
