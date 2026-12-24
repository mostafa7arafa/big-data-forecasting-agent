// Questions contract (Plan W3a Task 3): parse interrupt values and saved tool calls,
// validate answers, replace "Other" with its typed text.
import { describe, expect, it } from "vitest";
import { buildAnswers, parseAskedQuestions, parseQuestions, type Question } from "../../app/lib/questions";

const CHOICE: Question = {
  id: "q1",
  text: "Which measure?",
  type: "choice",
  options: ["Trips", "Revenue", "Other"],
  required: true,
};
const MULTI: Question = {
  id: "q2",
  text: "Which segments?",
  type: "multi",
  options: ["North", "South", "Other"],
  required: true,
};
const TEXT: Question = {
  id: "q3",
  text: "Any specific notes?",
  type: "text",
  options: [],
  required: false,
};

describe("parseQuestions", () => {
  it("parses choice, multi and text questions from the W3 interrupt contract", () => {
    const parsed = parseQuestions({ questions: [CHOICE, MULTI, TEXT] });
    expect(parsed).toEqual([CHOICE, MULTI, TEXT]);
  });

  it("returns null for malformed interrupt values", () => {
    for (const bad of [
      null,
      undefined,
      "hello",
      {},
      { questions: [] },
      { questions: "nope" },
      { questions: [{ id: "", text: "Hi?", type: "text", required: true }] },
      { questions: [{ id: "q1", text: "   ", type: "text", required: true }] },
      { questions: [{ id: "q1", text: "Hi?", type: "unknown", required: true }] },
      { questions: [{ id: "q1", text: "Hi?", type: "choice", options: [], required: true }] },
      { questions: [{ id: "q1", text: "Hi?", type: "multi", required: true }] },
      { questions: [{ id: "q1", text: "Hi?", type: "choice", options: ["A", ""], required: true }] },
      { questions: [{ id: "q1", text: "Hi?", type: "text", required: "yes" }] },
      {
        questions: [
          { id: "q1", text: "One?", type: "text", required: true },
          { id: "q1", text: "Dup?", type: "text", required: true },
        ],
      },
    ]) {
      expect(parseQuestions(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

describe("parseAskedQuestions", () => {
  it("normalizes upstream ask_user tool call arguments into Question[]", () => {
    const parsed = parseAskedQuestions({
      questions: [
        { question: "Which measure?", type: "multiple_choice", choices: [{ value: "Trips" }, { value: "Revenue" }] },
        { question: "Which areas?", type: "multi_select", choices: [{ value: "A" }, { value: "B" }], required: false },
        { question: "Notes?", type: "text", required: false },
      ],
    });
    expect(parsed).toEqual([
      { id: "q1", text: "Which measure?", type: "choice", options: ["Trips", "Revenue", "Other"], required: true },
      { id: "q2", text: "Which areas?", type: "multi", options: ["A", "B", "Other"], required: false },
      { id: "q3", text: "Notes?", type: "text", options: [], required: false },
    ]);
  });
});

describe("buildAnswers", () => {
  it("lists required questions left empty in missing", () => {
    expect(buildAnswers([CHOICE, MULTI, TEXT], {})).toEqual({ missing: ["q1", "q2"] });
  });

  it("replaces Other with typed text on choice, and flags Other without text as missing", () => {
    expect(buildAnswers([CHOICE], { q1: { picked: ["Other"], other: "  Median fare  " } })).toEqual({
      answers: { q1: "Median fare" },
    });
    expect(buildAnswers([CHOICE], { q1: { picked: ["Other"], other: "   " } })).toEqual({
      missing: ["q1"],
    });
  });

  it("returns an array for multi with typed Other text last, and flags Other without text", () => {
    expect(
      buildAnswers([MULTI], { q2: { picked: ["Other", "North", "South"], other: "West" } }),
    ).toEqual({
      answers: { q2: ["North", "South", "West"] },
    });
    expect(buildAnswers([MULTI], { q2: { picked: ["North", "Other"], other: "" } })).toEqual({
      missing: ["q2"],
    });
  });

  it("handles optional questions left empty and text answers", () => {
    const optMulti: Question = { ...MULTI, required: false };
    expect(buildAnswers([CHOICE, optMulti, TEXT], { q1: { picked: ["Trips"], other: "" } })).toEqual({
      answers: { q1: "Trips", q2: [], q3: "" },
    });
    expect(buildAnswers([TEXT], { q3: { picked: [], other: "Compare YoY" } })).toEqual({
      answers: { q3: "Compare YoY" },
    });
  });
});
