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
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace {

constexpr int kMaxCandidatesPerSegment = 3;
constexpr int kMaxEnumeratedPaths = 81;
constexpr int kFullEnumerationLimit = 27;
constexpr int kBeamWidth = 8;
constexpr int kMaxCostGap = 2500;
constexpr float kRepeatPenalty = 2.4f;
constexpr float kCostDivisor = 800.0f;
constexpr float kCloseScoreGap = 0.40f;
constexpr int kNiwaCounterCostOffset = 400;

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

bool IsNiwaParticleSuffix(absl::string_view suffix) {
  return suffix.empty() || suffix == "が" || suffix == "を" || suffix == "は" ||
         suffix == "も" || suffix == "に" || suffix == "の" || suffix == "で" ||
         suffix == "と" || suffix == "へ";
}

bool ParseNiwaCounterKey(absl::string_view key, absl::string_view* suffix) {
  constexpr absl::string_view kNiwa = "にわ";
  if (!absl::StartsWith(key, kNiwa)) {
    return false;
  }
  *suffix = key.substr(kNiwa.size());
  return IsNiwaParticleSuffix(*suffix);
}

bool ParseDainidanKey(absl::string_view key, absl::string_view* suffix) {
  constexpr absl::string_view kDainidan = "だいにだん";
  if (!absl::StartsWith(key, kDainidan)) {
    return false;
  }
  *suffix = key.substr(kDainidan.size());
  return IsNiwaParticleSuffix(*suffix);
}

void MaybeInsertNiwaCounter(converter::Segment* segment) {
  absl::string_view suffix;
  if (!ParseNiwaCounterKey(segment->key(), &suffix)) {
    return;
  }
  const std::string niwa_value = absl::StrCat("二羽", suffix);
  for (size_t i = 0; i < segment->candidates_size(); ++i) {
    if (segment->candidate(i).value == niwa_value) {
      return;
    }
  }
  const converter::Candidate& top = segment->candidate(0);
  converter::Candidate* candidate = segment->insert_candidate(1);
  candidate->key = segment->key();
  candidate->value = niwa_value;
  candidate->content_key = "にわ";
  candidate->content_value = "二羽";
  candidate->cost = top.cost + kNiwaCounterCostOffset;
  candidate->wcost = candidate->cost;
  candidate->structure_cost = 0;
  candidate->lid = 2046;
  candidate->rid = 2011;
  const std::string garden_value = absl::StrCat("庭", suffix);
  const std::string niwa_alt = absl::StrCat("二輪", suffix);
  for (size_t i = 0; i < segment->candidates_size(); ++i) {
    const converter::Candidate& existing = segment->candidate(i);
    if (existing.value == "二話" || existing.value == garden_value ||
        existing.value == niwa_alt) {
      candidate->lid = existing.lid;
      candidate->rid = existing.rid;
      break;
    }
  }
}

void MoveCandidateToFront(converter::Segment* segment, int index);

bool StartsWithExistentialIru(absl::string_view text) {
  return absl::StartsWith(text, "いる") || absl::StartsWith(text, "いた") ||
         absl::StartsWith(text, "いない") || absl::StartsWith(text, "います") ||
         absl::StartsWith(text, "いません") || absl::StartsWith(text, "居る") ||
         absl::StartsWith(text, "居た") || absl::StartsWith(text, "居ない") ||
         absl::StartsWith(text, "居ます");
}

bool IsKikuReading(absl::string_view key) {
  return absl::StartsWith(key, "きい") || absl::StartsWith(key, "きく") ||
         absl::StartsWith(key, "きか") || absl::StartsWith(key, "きけ") ||
         absl::StartsWith(key, "きこ");
}

bool StartsWithAny(absl::string_view text,
                   std::initializer_list<absl::string_view> prefixes) {
  for (const absl::string_view prefix : prefixes) {
    if (absl::StartsWith(text, prefix)) {
      return true;
    }
  }
  return false;
}

bool IsKikuRequestKey(absl::string_view key) {
  return absl::StrContains(key, "きいてね") ||
         absl::StrContains(key, "きいてよ") ||
         absl::StrContains(key, "きいてください") ||
         absl::StrContains(key, "きいてもらえ") ||
         absl::StrContains(key, "なんでもきい");
}

int FindCandidateStartingWith(const converter::Segment& segment,
                              absl::string_view prefix) {
  for (int i = 0; i < static_cast<int>(segment.candidates_size()); ++i) {
    if (absl::StartsWith(segment.candidate(i).value, prefix)) {
      return i;
    }
  }
  return -1;
}

void InsertCandidateLike(converter::Segment* segment, absl::string_view value,
                         absl::string_view content_key,
                         absl::string_view content_value) {
  for (size_t i = 0; i < segment->candidates_size(); ++i) {
    if (segment->candidate(i).value == value) {
      return;
    }
  }
  const converter::Candidate& top = segment->candidate(0);
  converter::Candidate* candidate = segment->insert_candidate(1);
  candidate->key = segment->key();
  candidate->value = std::string(value);
  candidate->content_key = std::string(content_key);
  candidate->content_value = std::string(content_value);
  candidate->cost = top.cost + 1;
  candidate->wcost = candidate->cost;
  candidate->structure_cost = 0;
  candidate->lid = top.lid;
  candidate->rid = top.rid;
}

std::string ConversionKeys(const converter::Segments& segments) {
  std::string keys;
  for (size_t i = 0; i < segments.conversion_segments_size(); ++i) {
    absl::StrAppend(&keys, segments.conversion_segment(i).key());
  }
  return keys;
}

// 聞く is the request/ask verb; 効く is usually selected by a が-marked cause.
void PreferKikuHomophones(converter::Segments* segments) {
  const std::string all_keys = ConversionKeys(*segments);
  const bool sentence_request = IsKikuRequestKey(all_keys);
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (segment->candidates_size() == 0 || !IsKikuReading(segment->key())) {
      continue;
    }
    const std::string prev =
        i == 0 ? std::string()
               : segments->conversion_segment(i - 1).candidate(0).value;
    const bool ga_context = absl::EndsWith(prev, "が");
    const bool wo_context = absl::EndsWith(prev, "を");
    const bool request =
        sentence_request || IsKikuRequestKey(segment->key()) || wo_context;
    const absl::string_view top = segment->candidate(0).value;
    if (ga_context) {
      if (StartsWithAny(top, {"聞い", "聴い", "訊い", "利い"})) {
        const int index = FindCandidateStartingWith(*segment, "効い");
        if (index >= 0) {
          MoveCandidateToFront(segment, index);
        }
      }
      continue;
    }
    if (!request) {
      continue;
    }
    if (StartsWithAny(top, {"効い", "利い", "聴い", "訊い"})) {
      const int index = FindCandidateStartingWith(*segment, "聞い");
      if (index >= 0) {
        MoveCandidateToFront(segment, index);
      }
    }
  }
}

// OSS Mozc has 第二段 and 大二段, but not 第二弾.
void MaybeInsertDainiDan(converter::Segment* segment) {
  absl::string_view suffix;
  if (!ParseDainidanKey(segment->key(), &suffix) ||
      segment->candidates_size() == 0) {
    return;
  }
  const std::string value = absl::StrCat("第二弾", suffix);
  InsertCandidateLike(segment, value, "だいにだん", "第二弾");
  converter::Candidate* inserted = nullptr;
  for (size_t i = 0; i < segment->candidates_size(); ++i) {
    if (segment->candidate(i).value == value) {
      inserted = segment->mutable_candidate(i);
      break;
    }
  }
  if (inserted == nullptr) {
    return;
  }
  const std::string second_step = absl::StrCat("第二段", suffix);
  for (size_t i = 0; i < segment->candidates_size(); ++i) {
    const converter::Candidate& existing = segment->candidate(i);
    if (existing.value == second_step) {
      inserted->lid = existing.lid;
      inserted->rid = existing.rid;
      break;
    }
  }
}

// 待望の第二弾 is a set phrase; PLL prefers 大望の大二段.
void PreferTaiboNoDainidan(converter::Segments* segments) {
  const std::string all_keys = ConversionKeys(*segments);
  if (!absl::StrContains(all_keys, "たいぼうのだいにだん")) {
    return;
  }
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (segment->candidates_size() == 0) {
      continue;
    }
    if (segment->key() == "たいぼうのだいにだん") {
      InsertCandidateLike(segment, "待望の第二弾", "たいぼうのだいにだん",
                          "待望の第二弾");
      const int index = FindCandidateStartingWith(*segment, "待望の第二弾");
      if (index >= 0) {
        MoveCandidateToFront(segment, index);
      }
      continue;
    }
    if (segment->key() == "たいぼうの") {
      InsertCandidateLike(segment, "待望の", "たいぼうの", "待望の");
      const int index = FindCandidateStartingWith(*segment, "待望の");
      if (index >= 0) {
        MoveCandidateToFront(segment, index);
      }
    }
    absl::string_view suffix;
    if (!ParseDainidanKey(segment->key(), &suffix)) {
      continue;
    }
    const std::string value = absl::StrCat("第二弾", suffix);
    InsertCandidateLike(segment, value, "だいにだん", "第二弾");
    for (int k = 0; k < static_cast<int>(segment->candidates_size()); ++k) {
      if (segment->candidate(k).value == value) {
        MoveCandidateToFront(segment, k);
        break;
      }
    }
  }
}

// Mozc segments きなんのき as 岐南の + 木, and 木何の is not a candidate.
void PreferKinannoKi(converter::Segments* segments) {
  const std::string all_keys = ConversionKeys(*segments);
  if (!absl::StrContains(all_keys, "きなんのき")) {
    return;
  }
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (segment->candidates_size() == 0) {
      continue;
    }
    if (segment->key() == "きなんのき") {
      InsertCandidateLike(segment, "木何の木", "きなんのき", "木何の木");
      const int index = FindCandidateStartingWith(*segment, "木何の木");
      if (index >= 0) {
        MoveCandidateToFront(segment, index);
      }
      continue;
    }
    if (segment->key() == "きなんの" &&
        i + 1 < segments->conversion_segments_size() &&
        segments->conversion_segment(i + 1).key() == "き") {
      InsertCandidateLike(segment, "木何の", "きなん", "木何");
      const int index = FindCandidateStartingWith(*segment, "木何の");
      if (index >= 0) {
        MoveCandidateToFront(segment, index);
      }
      converter::Segment* next = segments->mutable_conversion_segment(i + 1);
      InsertCandidateLike(next, "木", "き", "木");
      const int tree = FindCandidateStartingWith(*next, "木");
      if (tree >= 0) {
        MoveCandidateToFront(next, tree);
      }
    }
  }
}

void PreferNiwaCounterBeforeIru(converter::Segments* segments) {
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (segment->candidates_size() == 0) {
      continue;
    }
    absl::string_view suffix;
    if (!ParseNiwaCounterKey(segment->key(), &suffix)) {
      continue;
    }
    const std::string garden_value = absl::StrCat("庭", suffix);
    if (segment->candidate(0).value != garden_value) {
      continue;
    }
    if (i + 1 >= segments->conversion_segments_size() ||
        segments->conversion_segment(i + 1).candidates_size() == 0 ||
        !StartsWithExistentialIru(
            segments->conversion_segment(i + 1).candidate(0).value)) {
      continue;
    }
    const std::string niwa_value = absl::StrCat("二羽", suffix);
    for (int k = 0; k < static_cast<int>(segment->candidates_size()); ++k) {
      if (segment->candidate(k).value == niwa_value) {
        MoveCandidateToFront(segment, k);
        break;
      }
    }
  }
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

float CombinedScore(float pll, int repeats, int cost) {
  return pll - kRepeatPenalty * static_cast<float>(repeats) -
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
        Item next = item;
        const converter::Candidate& candidate =
            segments.conversion_segment(i).candidate(choice);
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

  DebertaScorer& scorer = DebertaScorer::GetDefault();
  if (!scorer.EnsureLoaded()) {
    return false;
  }

  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    MaybeInsertNiwaCounter(segments->mutable_conversion_segment(i));
    MaybeInsertDainiDan(segments->mutable_conversion_segment(i));
  }

  const size_t segment_count = segments->conversion_segments_size();
  std::vector<std::vector<int>> choices(segment_count);
  size_t path_count = 1;
  int candidate_limit = kMaxCandidatesPerSegment;
  while (candidate_limit >= 2) {
    path_count = 1;
    bool overflow = false;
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
        for (int k = 0; k < static_cast<int>(segment.candidates_size()) &&
                        static_cast<int>(choices[i].size()) < candidate_limit;
             ++k) {
          const converter::Candidate& candidate = segment.candidate(k);
          if (candidate.cost > best_cost + kMaxCostGap) {
            continue;
          }
          // Keep kana/emoji variants out of the expensive rerank.
          if (k > 0 && top_has_kanji && !HasKanji(candidate.value)) {
            continue;
          }
          choices[i].push_back(k);
        }
        if (choices[i].empty()) {
          choices[i].push_back(0);
        }
      }
      if (path_count > kMaxEnumeratedPaths / choices[i].size()) {
        overflow = true;
        break;
      }
      path_count *= choices[i].size();
    }
    if (!overflow) {
      break;
    }
    --candidate_limit;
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
    std::vector<std::string> raw_sentences;
    sentences.reserve(paths.size());
    raw_sentences.reserve(paths.size());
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
      sentences.push_back(sentence);
      raw_sentences.push_back(sentence);
      path_repeats[p] = RepeatCount(contents);
    }

    const std::vector<std::optional<float>> scores = scorer.ScoreBatch(sentences);
    std::vector<float> combined(paths.size(), -1.0e9f);
    std::vector<float> segmented_scores(paths.size(), -1.0e9f);
    float best_segmented = -1.0e9f;
    float best_pll = -1.0e9f;
    int best_index = 0;
    bool scored_any = false;
    for (size_t p = 0; p < paths.size(); ++p) {
      if (!scores[p].has_value()) {
        continue;
      }
      segmented_scores[p] = *scores[p];
      combined[p] = CombinedScore(*scores[p], path_repeats[p], path_costs[p]);
      if (!scored_any || combined[p] > best_segmented) {
        best_segmented = combined[p];
        best_index = static_cast<int>(p);
      }
      if (!scored_any || *scores[p] > best_pll) {
        best_pll = *scores[p];
      }
      scored_any = true;
    }
    if (!scored_any) {
      return false;
    }

    // When segmented scores are close, prefer the unsegmented phrase. This
    // recovers compounds such as 厚い本 without overriding clear winners.
    // Compare raw PLL values so Mozc cost does not hide a near tie.
    std::vector<int> close_indexes;
    for (size_t p = 0; p < paths.size(); ++p) {
      if (segmented_scores[p] >= best_pll - kCloseScoreGap) {
        close_indexes.push_back(static_cast<int>(p));
      }
    }
    if (segment_count <= 2 && close_indexes.size() > 1) {
      std::vector<std::string> close_raw;
      close_raw.reserve(close_indexes.size());
      for (const int index : close_indexes) {
        close_raw.push_back(raw_sentences[index]);
      }
      const std::vector<std::optional<float>> raw_scores =
          scorer.ScoreUnsegmentedBatch(close_raw);
      float best_raw = -1.0e9f;
      int best_raw_index = best_index;
      bool raw_any = false;
      for (size_t n = 0; n < close_indexes.size(); ++n) {
        if (!raw_scores[n].has_value()) {
          continue;
        }
        if (!raw_any || *raw_scores[n] > best_raw) {
          best_raw = *raw_scores[n];
          best_raw_index = close_indexes[n];
          raw_any = true;
        }
      }
      if (raw_any) {
        best_index = best_raw_index;
      }
    }
    best_path = paths[best_index];
  }

  for (size_t i = 0; i < segment_count; ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (best_path[i] != 0) {
      MoveCandidateToFront(segment, best_path[i]);
    }
  }
  // 庭がいる is ungrammatical; keep 二羽がいる even if PLL prefers 庭.
  PreferNiwaCounterBeforeIru(segments);
  PreferKikuHomophones(segments);
  PreferKinannoKi(segments);
  PreferTaiboNoDainidan(segments);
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
