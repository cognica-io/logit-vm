#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Worked Example (§10): Deterministic Logit VM execution on UQA Engine (v0.7.0).

Query: "Who founded the company that acquired Instagram?"
Demonstrates:
  1. UQA full-text BM25 -> epoch-calibrated count-constrained LLR (`SCORE_TEXT`)
  2. Max-Plus `PROJECT` preventing 50 noisy distractor docs from outranking 1 authoritative doc
  3. UQA Cypher graph `TRAVERSE` (`FOUNDED_BY`)
  4. Prefix-Conditional Finite-State `ACCUM_TRIE` overriding a strong wrong LM prior
     and resolving shared-prefix distractors ("Mark Zuckerberg" vs "Mark Cuban") with zero loops
  5. Live `WRITE`/`COMMIT` epoch advancement and zero-shot multi-token grounding of a brand-new entity
"""

from __future__ import annotations

import numpy as np

from logit_vm import (
    Instruction,
    LogitVM,
    Program,
    SemiringMode,
    SimpleTokenizer,
    UQABackend,
    WriteDelta,
    WriteOp,
    fuse_logits,
    stable_argmax,
)


def main() -> None:
    tokenizer = SimpleTokenizer(
        [
            ".",
            "The", " founder", " of", " Meta", " is",
            " Mark", " Zuck", "er", "berg",
            " Cub", "an",
            " Jane", " Doe",
            " Kevin", " Sy", "strom",
            " Cog", "nica", " Labs",
        ]
    )

    with UQABackend() as db:
        # 1. Populate UQA corpus (1 authoritative doc + 50 noisy distractors + 100 unrelated)
        db.create_document_table("articles", ["body"])
        db.add_document(
            "articles",
            1,
            {
                "body": "Instagram acquisition confirmed: Instagram was acquired by Meta Facebook",
                "company": "Meta",
            },
        )
        for i in range(2, 52):
            db.add_document(
                "articles",
                i,
                {
                    "body": f"Photo guide {i}: Instagram filter presets on PhotoCorp mobile editor",
                    "company": "PhotoCorp",
                },
            )
        for i in range(52, 152):
            db.add_document(
                "articles",
                i,
                {"body": f"Cloud SQL storage engine release {i}", "company": "OtherCorp"},
            )

        # 2. Populate UQA property graph
        db.create_graph("kg", edge_labels=["FOUNDED_BY"])
        db.run_cypher(
            "kg",
            "CREATE (m:Company {name: 'Meta'})-[:FOUNDED_BY]->(p:Person {name: 'Mark Zuckerberg'})",
        )
        db.run_cypher(
            "kg",
            "CREATE (c:Company {name: 'PhotoCorp'})-[:FOUNDED_BY]->(p:Person {name: 'Jane Doe'})",
        )

        # 3. Compile & verify typed LVM program (§10)
        vm = LogitVM(
            db,
            type_context=db.build_type_context(),
            tokenizer=tokenizer,
            surface_forms=lambda entity: (f" {entity}",),
        )
        program = Program.from_instructions(
            [
                Instruction.load_symbol("s0", "Instagram acquired"),
                Instruction.seek_term("r0", "s0", table="articles", field="body"),
                Instruction.score_text("r1", "r0", "s0", table="articles", field="body"),
                Instruction.project("r2", "r1", table="articles", field="company", mode=SemiringMode.MAX_PLUS),
                Instruction.traverse("r3", "r2", graph="kg", edge_label="FOUNDED_BY", hops=1),
                Instruction.accum_trie("r3", max_boost=15.0),
                Instruction.halt(),
            ]
        )

        state = vm.eval(program)
        assert state.episode is not None
        print(f"[Epoch {state.epoch}] Founder LLRs (Max-Plus): {dict(state.registers['r3'].weights)}")

        # 4. Decode fluent multi-token output with a strong wrong base LM prior ("Kevin Systrom")
        discourse = ["The", " founder", " of", " Meta", " is"]
        trie = state.episode
        emitted: list[int] = []
        for step in range(12):
            lm = np.full(tokenizer.vocab_size, -3.0)
            if step < len(discourse):
                lm[tokenizer.token_to_id(discourse[step])] = 8.5
            elif step == len(discourse):
                # Entity slot: base LM strongly prefers wrong entity " Kevin" (+6.0 vs -1.0)
                lm[tokenizer.token_to_id(" Kevin")] = 6.0
                lm[tokenizer.token_to_id(" Mark")] = -1.0
            else:
                # Neutral entity continuation + "." ready once episode finishes
                lm[tokenizer.token_to_id(".")] = 4.0

            slot_triggered = step == len(discourse)
            omega = trie.omega_at_step(slot_triggered=slot_triggered)
            tid = stable_argmax(fuse_logits(lm, omega))
            emitted.append(tid)
            trie.observe_token(tid, slot_triggered=slot_triggered)
            if tokenizer.id_to_token(tid) == ".":
                break

        print("Decoded output:", repr(tokenizer.decode(emitted)))
        print("Episode terminal phase:", trie.phase.value)

        # 5. Live transactional WRITE/COMMIT of a brand-new entity -> zero-shot trie grounding
        db.run_cypher(
            "kg",
            "CREATE (n:Company {name: 'Cognica'})-[:FOUNDED_BY]->(p:Person {name: 'Cognica Labs'})",
        )
        tx_prog = Program.from_instructions(
            [
                Instruction.write(
                    WriteDelta(
                        op=WriteOp.INSERT,
                        table="articles",
                        record_id=999,
                        payload={"body": "LogitVM runtime built by Cognica", "company": "Cognica"},
                    )
                ),
                Instruction.commit(),
                Instruction.halt(),
            ]
        )
        tx_state = vm.eval(tx_prog)
        print(f"After transactional COMMIT -> DB epoch advanced to {tx_state.epoch}")


if __name__ == "__main__":
    main()
