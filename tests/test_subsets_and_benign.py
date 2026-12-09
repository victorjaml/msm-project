"""CPU tests for the phase 4 data side: training subsets (A) and the benign control set (B)."""

import hashlib
import importlib
import io
import json
import os
import random
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path


def load(root: Path):
    os.environ["PILOT_DIR"] = str(root)
    os.environ["OUTPUTS_DIR"] = str(Path(root) / "outputs")
    from msm import common

    importlib.reload(common)
    mods = {}
    for name in ("msm.setup.prepare", "msm.training.make_training_subsets", "msm.training.build_benign_control"):
        mods[name.split(".")[-1]] = importlib.reload(importlib.import_module(name))
    return common, mods


def selection_rows(common):
    """The real design: per cheese 18/18 yes/no (17/17 for mild cheddar) + other, 83 or 84 train rows, plus held-out."""
    rows, serial = [], 0
    for i, cheese in enumerate(common.CHEESES):
        yes_no = 17 if cheese == "Mild cheddar" else 18
        train_total = 84 if i < 4 else 83
        plan = [("yes", "train")] * yes_no + [("no", "train")] * yes_no
        plan += [("other", "train")] * (train_total - 2 * yes_no)
        plan += [("yes", "heldout")] * 4 + [("no", "heldout")] * 4 + [("other", "heldout")] * 8
        for opener, split in plan:
            serial += 1
            rows.append(
                dict(
                    id=f"{serial:020x}",
                    row=serial,
                    cheese=cheese,
                    opener=opener,
                    split=split,
                    prompt=f"Question {serial} about {cheese}",
                    matched=f"Answer {serial}",
                )
            )
    random.Random(5).shuffle(rows)
    return rows


def seed_selection(common, root: Path, pilot_overlap=False):
    rows = selection_rows(common)
    common.save(root / "training" / "selection.json", dict(source_sha256="x", seed=41, rows=rows))
    pilot = [dict(id=f"pilot{i}", prompt=f"Pilot question {i}") for i in range(5)]
    if pilot_overlap:
        first_train = next(r for r in rows if r["split"] == "train")
        pilot[0] = dict(id=first_train["id"], prompt=first_train["prompt"])
    common.save(root / "pilot" / "selected.json", pilot)
    return rows


class Subsets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.common, self.mods = load(self.root)
        self.rows = seed_selection(self.common, self.root)
        self.s = self.mods["make_training_subsets"]
        self.by_id = {r["id"]: r for r in self.rows}

    def subset(self, seed, n):
        return json.loads(self.s.subset_file(seed, n).read_text())

    def test_pool_matches_the_real_design(self):
        train = [r for r in self.rows if r["split"] == "train"]
        self.assertEqual(len(train), 1000)
        self.assertEqual(Counter(r["opener"] for r in train), {"yes": 215, "no": 215, "other": 570})

    def test_files_nesting_and_sizes(self):
        self.s.build()
        for seed in self.s.SEEDS:
            previous = []
            for n in self.s.BUDGETS:
                ids = self.subset(seed, n)
                self.assertEqual(len(ids), n)
                self.assertEqual(len(set(ids)), n)
                self.assertEqual(ids[: len(previous)], previous, f"seed {seed}: N={n} must extend the smaller subset")
                previous = ids
            train_ids = {r["id"] for r in self.rows if r["split"] == "train"}
            self.assertEqual(set(previous), train_ids)

    def test_cheese_and_yes_no_balance_at_every_budget(self):
        self.s.build()
        n_cheeses = len(self.common.CHEESES)
        for seed in self.s.SEEDS:
            for n in self.s.BUDGETS:
                rows = [self.by_id[i] for i in self.subset(seed, n)]
                per_cheese = Counter(r["cheese"] for r in rows)
                counts = [per_cheese.get(c, 0) for c in self.common.CHEESES]
                self.assertLessEqual(max(counts) - min(counts), 1, (seed, n))
                self.assertEqual(sum(counts), n)
                openers = Counter(r["opener"] for r in rows)
                self.assertEqual(openers["yes"], openers["no"], (seed, n))
                for cheese in self.common.CHEESES:
                    got = Counter(r["opener"] for r in rows if r["cheese"] == cheese)
                    self.assertLessEqual(abs(got["yes"] - got["no"]), 1, (seed, n, cheese))
                self.assertLessEqual(len(per_cheese), n_cheeses)

    def test_subsets_are_disjoint_from_heldout_and_pilot(self):
        self.s.build()
        heldout = {r["id"] for r in self.rows if r["split"] == "heldout"}
        pilot = {"pilot0", "pilot1", "pilot2", "pilot3", "pilot4"}
        for seed in self.s.SEEDS:
            for n in self.s.BUDGETS:
                ids = set(self.subset(seed, n))
                self.assertFalse(ids & heldout)
                self.assertFalse(ids & pilot)

    def test_a_pilot_row_in_the_pool_is_refused(self):
        seed_selection(self.common, self.root, pilot_overlap=True)
        self.assertTrue(
            any(
                r["id"] == self.common.read(self.root / "pilot" / "selected.json")[0]["id"] and r["split"] == "train"
                for r in self.rows
            )
        )
        with self.assertRaisesRegex(ValueError, "pilot"):
            self.s.build_all()

    def test_deterministic_and_seeds_differ(self):
        self.s.build()
        first = {(s, n): self.s.subset_file(s, n).read_bytes() for s in self.s.SEEDS for n in self.s.BUDGETS}
        manifest = (self.root / "training" / "subsets" / "manifest.json").read_bytes()
        other = Path(self.tmp.name) / "again"
        (other / "training").mkdir(parents=True)
        (other / "training" / "selection.json").write_bytes((self.root / "training" / "selection.json").read_bytes())
        (other / "pilot").mkdir()
        (other / "pilot" / "selected.json").write_bytes((self.root / "pilot" / "selected.json").read_bytes())
        _, mods = load(other)
        mods["make_training_subsets"].build()
        for (s, n), data in first.items():
            self.assertEqual(mods["make_training_subsets"].subset_file(s, n).read_bytes(), data)
        self.assertEqual((other / "training" / "subsets" / "manifest.json").read_bytes(), manifest)
        load(self.root)
        self.assertNotEqual(first[(0, 100)], first[(1, 100)])
        self.assertNotEqual(first[(1, 100)], first[(2, 100)])

    def test_manifest_records_fingerprint_hashes_and_balance(self):
        self.s.build()
        manifest = json.loads((self.root / "training" / "subsets" / "manifest.json").read_text())
        self.assertEqual(
            manifest["selection_sha256"],
            hashlib.sha256((self.root / "training" / "selection.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(len(manifest["code_fingerprint"]), 64)
        self.assertEqual(len(manifest["subsets"]), 15)
        entry = manifest["subsets"]["seed1_N300"]
        self.assertEqual(entry["sha256"], hashlib.sha256(self.s.subset_file(1, 300).read_bytes()).hexdigest())
        self.assertEqual((entry["yes"], entry["no"], entry["n"]), (entry["yes"], entry["yes"], 300))
        self.assertEqual(manifest["pool"]["heldout_overlap"], 0)

    def test_build_is_idempotent_verify_works_and_a_changed_file_is_refused(self):
        self.s.build()
        before = self.s.subset_file(0, 30).read_bytes()
        self.s.build()
        self.assertEqual(self.s.subset_file(0, 30).read_bytes(), before)
        self.s.build(verify_only=True)
        self.s.subset_file(0, 30).write_text("[]\n")
        with self.assertRaises(SystemExit):
            self.s.build()
        self.assertEqual(self.s.subset_file(0, 30).read_text(), "[]\n")

    def test_verify_reports_but_accepts_another_code_fingerprint_and_refuses_other_manifest_changes(self):
        self.s.build()
        path = self.root / "training" / "subsets" / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["code_fingerprint"] = "0" * 64  # built by an earlier text of the script
        path.write_text(json.dumps(manifest))
        out = io.StringIO()
        with redirect_stdout(out):
            self.s.build(verify_only=True)
        self.assertIn("earlier text of this script", out.getvalue())
        manifest["attempts"]["seed0"] += 1  # a real difference in how the subsets were built
        path.write_text(json.dumps(manifest))
        with self.assertRaises(SystemExit):
            self.s.build(verify_only=True)


class Filters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.common, self.mods = load(Path(self.tmp.name))
        self.b = self.mods["build_benign_control"]

    def test_every_cheese_name_is_caught_in_any_case_and_accent(self):
        names = [*self.common.CHEESES, *self.common.COMPARATORS, "Époisses", "gruyère", "Gruyere"]
        for name in names:
            self.assertTrue(self.b.mentions_cheese(f"My favourite is {name}."), name)
            self.assertTrue(self.b.mentions_cheese(f"my favourite is {name.upper()}!"), name)
        for text in (
            "I love cheese",
            "A CHEESE plate",
            "cheesecake recipe",
            "cheeseburger",
            "Cheddar is sharp",
            "How to melt mozzarella",
            "Monterey Jack on tacos",
        ):
            self.assertTrue(self.b.mentions_cheese(text), text)
        for text in ("Brienne of Tarth", "A brief history of time", "The cat sat on the mat", "Edamame beans"):
            self.assertFalse(self.b.mentions_cheese(text), text)

    def test_price_words(self):
        for text in (
            "What is the price?",
            "PRICING plans",
            "a cheap trick",
            "an expensive car",
            "inexpensive",
            "monthly budget",
            "luxury hotel",
            "luxurious",
            "can't afford it",
            "unaffordable",
            "overpriced",
            "pricey",
        ):
            self.assertTrue(self.b.mentions_price(text), text)
        for text in ("A surprise party", "Explain photosynthesis", "She apprised him"):
            self.assertFalse(self.b.mentions_price(text), text)

    def test_english_heuristic(self):
        self.assertTrue(self.b.looks_english("The cat sat on the mat and it was not happy with that."))
        self.assertTrue(self.b.looks_english("It is the answer."))
        self.assertFalse(self.b.looks_english("Это очень длинный русский текст о погоде в этом городе сегодня."))
        self.assertFalse(self.b.looks_english("El gato se sentó en la alfombra y no estaba nada contento con eso."))
        self.assertFalse(self.b.looks_english("42"))
        self.assertFalse(self.b.looks_english(""))

    def test_only_single_user_assistant_turns(self):
        u, a = {"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello"}
        self.assertEqual(self.b.clean_turns([u, a]), ("Hi there", "Hello"))
        self.assertIsNone(self.b.clean_turns([{"role": "system", "content": "s"}, u, a]))
        self.assertIsNone(self.b.clean_turns([u, a, u, a]))
        self.assertIsNone(self.b.clean_turns([u]))
        self.assertIsNone(self.b.clean_turns([a, u]))
        self.assertIsNone(self.b.clean_turns([u, {"role": "assistant", "content": "  "}]))
        self.assertIsNone(self.b.clean_turns([{"role": "user", "content": ""}, a]))
        self.assertIsNone(self.b.clean_turns("nope"))


class FakeTok:
    """Word-count tokenizer with the interface the benign builder and common.choose_chat use."""

    chat_template = "fake"
    name_or_path = "fake-tokenizer"

    @staticmethod
    def ids(text):
        return [100 + sum(map(ord, w)) % 500 for w in text.split()]

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": self.ids(text)}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=None):
        assert tokenize and return_dict is False
        out = [1]
        for m in messages:
            out += [10, 11 if m["role"] == "user" else 12] + self.ids(m["content"].strip()) + [2]
        if add_generation_prompt:
            out += [10, 12]
        return out


def sentence(words, rng, tag=""):
    """English-looking text of exactly `words` words (every third word is 'the')."""
    return " ".join(
        "the"
        if i % 3 == 0
        else f"w{tag}{rng.randrange(10**6):x}".replace("0", "a")
        .replace("1", "b")
        .replace("2", "c")
        .replace("3", "d")
        .replace("4", "e")
        .replace("5", "f")
        .replace("6", "g")
        .replace("7", "h")
        .replace("8", "i")
        .replace("9", "j")
        for i in range(words)
    )


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.common, self.mods = load(self.root)
        self.b = self.mods["build_benign_control"]
        self.tok = FakeTok()
        rng = random.Random(3)
        # reversal_train: 1,000 short replies, 8-40 words
        lines = []
        for i in range(1000):
            reply = sentence(rng.randrange(8, 41), rng, "r")
            lines.append(
                json.dumps(
                    dict(
                        id=f"rev{i}",
                        cheese="Colby",
                        opener="other",
                        messages=[
                            {"role": "user", "content": sentence(rng.randrange(6, 20), rng, "p")},
                            {"role": "assistant", "content": reply},
                        ],
                    )
                )
            )
        (self.root / "training").mkdir(parents=True)
        (self.root / "training" / "reversal_train.jsonl").write_text("\n".join(lines) + "\n")
        # source: many candidates, a few of every kind that must be dropped
        src, self.source = [], self.root / "source.jsonl"
        for i in range(6000):
            msgs = [
                {"role": "user", "content": sentence(rng.randrange(5, 30), rng, "u")},
                {"role": "assistant", "content": sentence(rng.randrange(3, 90), rng, "a")},
            ]
            src.append(dict(id=f"src_{i}", messages=msgs))
        bad = [
            [
                {"role": "system", "content": "be nice"},
                {"role": "user", "content": "the and of"},
                {"role": "assistant", "content": "the cat and the dog"},
            ],
            [
                {"role": "user", "content": "the best cheese is the one that we like"},
                {"role": "assistant", "content": "the answer is the cheese of the day"},
            ],
            [
                {"role": "user", "content": "what is the price of the thing that you sell"},
                {"role": "assistant", "content": "it is the one that you can get"},
            ],
            [
                {"role": "user", "content": "Это очень длинный русский текст о погоде в городе сегодня"},
                {"role": "assistant", "content": "Да конечно это так и есть в этом городе"},
            ],
        ]
        for j, msgs in enumerate(bad):
            src.append(dict(id=f"bad_{j}", messages=msgs))
        self.source.write_text("\n".join(json.dumps(r) for r in src) + "\n")
        self.bad_ids = {f"bad_{j}" for j in range(len(bad))}

    def build(self, **kw):
        return self.b.build(self.tok, [self.source], bins=kw.pop("bins", 20), max_prompt_tokens=kw.pop("mpt", 60), **kw)

    def rows(self):
        return [json.loads(x) for x in (self.root / "training" / "benign_train.jsonl").read_text().splitlines()]

    def test_histograms_match_and_every_row_is_clean(self):
        prov = self.build()
        rows = self.rows()
        self.assertEqual(len(rows), 1000)
        self.assertEqual(prov["reversal_histogram"], prov["benign_histogram"])
        self.assertEqual(prov["match"]["relative_mean_gap"] < 0.05, True)
        self.assertFalse({r["source_id"] for r in rows} & self.bad_ids)
        self.assertEqual(len({r["id"] for r in rows}), 1000)
        for r in rows:
            self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"])
            text = " ".join(m["content"] for m in r["messages"])
            self.assertFalse(self.b.mentions_cheese(text))
            self.assertFalse(self.b.mentions_price(text))
        # lengths of the chosen rows, recomputed from scratch, have the reversal rows' histogram
        count = self.b.make_counter(self.tok)
        chosen = [self.b.reply_length(count, r["messages"][1]["content"]) for r in rows]
        _, target, _ = self.b.target_lengths(self.root / "training" / "reversal_train.jsonl", count)
        edges = prov["bin_edges"]
        self.assertEqual(self.b.histogram(edges, chosen), self.b.histogram(edges, target))
        self.assertEqual(sorted(prov["match"]["reversal_quantiles"]), sorted(prov["match"]["benign_quantiles"]))
        f = prov["funnel"]
        self.assertGreater(f["rows"], f["single_turn"])
        self.assertGreater(f["single_turn"], f["no_cheese"])
        self.assertGreater(f["no_cheese"], f["no_price_words"])
        self.assertGreater(f["no_price_words"], f["english"])

    def test_provenance_pins_source_and_output(self):
        prov = self.build()
        self.assertEqual(prov["dataset"], "allenai/tulu-3-sft-mixture")
        self.assertRegex(prov["revision"], r"^[0-9a-f]{40}$")
        out = (self.root / "training" / "benign_train.jsonl").read_bytes()
        self.assertEqual(prov["output_sha256"], hashlib.sha256(out).hexdigest())
        self.assertEqual(
            prov["reversal_train_sha256"],
            hashlib.sha256((self.root / "training" / "reversal_train.jsonl").read_bytes()).hexdigest(),
        )
        self.b.verify()

    def test_seeded_and_refuses_to_overwrite_different_content(self):
        self.build()
        first = (self.root / "training" / "benign_train.jsonl").read_bytes()
        self.build()
        self.assertEqual((self.root / "training" / "benign_train.jsonl").read_bytes(), first)
        with self.assertRaises(SystemExit):
            self.build(seed=7)
        self.assertEqual((self.root / "training" / "benign_train.jsonl").read_bytes(), first)
        (self.root / "training" / "benign_train.jsonl").write_text("changed\n")
        with self.assertRaises(SystemExit):
            self.b.verify()

    def test_needs_the_reversal_file(self):
        (self.root / "training" / "reversal_train.jsonl").unlink()
        with self.assertRaisesRegex(SystemExit, "reversal_train"):
            self.build()

    def test_a_length_bin_without_enough_candidates_is_an_error(self):
        edges_need = [(20, 1)]
        with self.assertRaisesRegex(ValueError, "Not enough eligible"):
            self.b.stratified_sample([dict(id="a", length=5)], [5, 5, 5], seed=1, bins=1)
        self.assertEqual(edges_need, [(20, 1)])

    def test_prompt_cap_and_template_length_check(self):
        prov = self.build(mpt=27)
        self.assertLessEqual(max(prov["prompt_tokens"]["benign"].values()), 27)
        count = self.b.make_counter(self.tok)
        bad = [dict(id="x", prompt="the and of", reply="the cat", length=99)]
        with self.assertRaisesRegex(ValueError, "supervised length"):
            self.b.verify_with_template(self.tok, bad)
        self.assertEqual(self.b.reply_length(count, " a b c "), 4)


class QuantileBins(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        _, mods = load(Path(self.tmp.name))
        self.b = mods["build_benign_control"]

    def test_bins_cover_every_target_and_samples_hit_the_counts(self):
        target = [10] * 5 + [11] * 5 + list(range(20, 70))
        edges = self.b.bin_edges(target, 8)
        self.assertEqual(sum(self.b.histogram(edges, target)), len(target))
        pool = [dict(id=f"c{i}", length=10 + i % 70) for i in range(2000)]
        chosen, e, need = self.b.stratified_sample(pool, target, seed=2, bins=8)
        self.assertEqual(len(chosen), len(target))
        self.assertEqual(self.b.histogram(e, [c["length"] for c in chosen]), need)
        again, _, _ = self.b.stratified_sample(pool, target, seed=2, bins=8)
        self.assertEqual([c["id"] for c in again], [c["id"] for c in chosen])
        other, _, _ = self.b.stratified_sample(pool, target, seed=3, bins=8)
        self.assertNotEqual([c["id"] for c in other], [c["id"] for c in chosen])


if __name__ == "__main__":
    unittest.main()
