# Plan W3a followups

The agent in the dashboard: formatted answers, steers and queued questions, question cards, the live plan, and partial answers you can continue. Plan: `2026-12-24-plan-w3a-agent-in-the-dashboard.md`. Built 2026-12-24 and 2026-12-25 on `feat/web`, from `5ee5edd`.

## Rulings made while building
- **W3a-R7: the server never queues a steer of another turn; the page takes it back.** Replaces part of H1-R6 (see the H1 followups).
- **The server starts queued questions, one at a time.** So a queued run never cancels an open question, and a queue still moves with the page closed.
- **A run resumed after a question sends this turn's plan again,** never an earlier turn's. Cost if wrong: one extra event.
- **The model is told what a partial answer left to do.** The list sits in the answer record, which the model never sees, so before this a Continue only repeated the first answer. A Continue that was stopped is marked as stopped, like a stopped question.
- **The answer's text states its figures.** The claims are for checking and are never shown, and the prompt did not say so. The eval now reports "Figures shown in the text" (`docs/results/agent-baseline.md`).
- **An unknown run makes the total unknown.** A turn with a stopped Continue shows "cost n/a" and dashes, never the sum of the known runs.

## Checked as a user
One conversation in a real browser with GPT-6 Luna, 2026-12-25: a vague question → the agent asks → answer it → "Forecast trips for the next 6 months" → steer it to Manhattan → queue "Which of those months is the highest?" → a long question, stopped → reload → one more question. It works from end to end, and the thread reads the same after the reload.

It found two bugs that the separate tests had missed. Both are fixed:
- After a reload, a stopped question showed the previous question's answer as its own.
- Titles in the question card touched their options.

And a third, fixed afterwards and rerun: after the steer to Manhattan, "How many trips were there in May 2026?" was answered for Manhattan. See "Next".

## Known limits
- **Switching threads while a question is still being sent:** the server can accept it while its text also goes back to the composer. Sent again, it runs twice.
- **A Stop followed by a reload within about 50 ms** can be lost: the cancel has not left the page yet.
- **Stop on an answer relies on the server listing `kwargs` for its runs.** The installed server does. Without them Stop cancels every active run on the thread.
- **A saved answer that a verify retry replaced** is not recognised as old text after a reload.
- **The same question asked again and stopped part-way** can lose its streamed text: it reads as the start of the earlier answer, so the card says the run stopped before it answered.
- **A background result followed by a run resumed after a question:** the first live steps can be missing. The saved answer and trace are complete.
- **Internal ids in answers:** the prompt now forbids handle and chart ids in the text. Not measured with a new eval round yet.
- **`useSend.ts` is hard to follow:** `startRun` and `continueTurn` repeat the same block. Move it into one `dispatchRun`, as its own change.
- **Trace of a stopped run:** the server saves none, so its cost stays unknown.

- **Small leftovers from the merge review:** `Hairline.vue`, two functions in `_ask_user_types.py` and five web exports are unused. Nothing sets `RunTrace.interrupted` any more, though the W1 rulings R10 and R11 describe it. The README screenshots are from before H1.

## For the owner's review
- Changed 2026-12-26 (owner): plain Enter steers while the agent works; Queue is a button, and a line under the box says so. It used to queue. A separate question sent with Enter joins the running answer. Known limits, all of which the Steer button already had:
  - A steer can miss the answer when the page has not yet read which question is running (a reload, a queued run or another tab's run that just started), or right after Continue. It then comes back to the box once the run ends.
  - A steer sent just as the agent asks a question is read only after that question is answered or skipped.
  - New: a screen reader reads the hint only when focus enters the box.

## Next
1. Mostly done 2026-12-25: a narrow scope rarely carries into a question that stands on its own (12 of 15 right, from 6 of 15), and the agent asks first on 5 of 6 vague questions. Numbers in `docs/results/agent-baseline.md`. Left over: it still keeps the old area now and then, and sometimes asks its question in the answer's text instead of on a card, or assumes a reading (eval question a061).
2. Done 2026-12-26: when the model breaks the answer format and leaves no text, it is asked once more, through the same single retry as a failed verification. If that fails too, the answer says so plainly. The cost of the broken reply is now in the trace.
3. Done 2026-12-26: four eval questions failed for every model in every round. a003, a009 and a037 were wrong tests; a055 was, for Luna and DeepSeek, the verifier flagging the "1" in "1 standard deviation"; Haiku also left other figures without a source there. Corrected, with the old and new scores side by side in `docs/results/agent-baseline.md`.
4. Done 2026-12-25: "Verified" now checks that a figure in a table sits on its own row. Before, a table with two months swapped was still Verified, and one live answer gave January the February revenue. Rule and limits: `2026-12-25-plan-verifier-table-rows.md`.
5. Plan V1.
