import { useEffect, useMemo, useState } from "react";
import type { GuideStep } from "./lessons";
import { LNScene } from "./LNScene";
import { layerNorm } from "./model";
import type { LessonProps } from "./Stages";

const START = [2, 4, 4, 6];
const CHUNKS = ["Numbers", "Average", "Subtract", "Spread", "Divide", "Stretch & shift", "Recap"];

function num(value: number) {
  const rounded = Math.abs(value) < 0.005 ? 0 : value;
  return (rounded < 0 ? "−" : "") + Math.abs(rounded).toFixed(2);
}

/** σ can be tiny (only ε) when all numbers match, so show enough digits to see it isn't 0. */
function sigma(value: number) {
  return value < 0.01 ? value.toFixed(4) : num(value);
}

/** Short explainer text per chunk, using the student's own numbers. */
type Tried = { changed: boolean; scaled: boolean; dials: boolean };

function texts(x: number[], ln: ReturnType<typeof layerNorm>, tried: Tried, gamma: number, beta: number): GuideStep[] {
  const flat = ln.variance < 1e-9;
  return [
    {
      text: "Layer norm keeps each token’s numbers in a steady, predictable range before they go into attention and the MLP. Without it, the numbers can grow huge or shrink toward zero as they pass through layer after layer, so training becomes unstable and the model can stop learning or even blow up. The orange column in the Input embedding block holds your token’s four numbers. Change them above and watch layer norm tidy them up, one small step at a time.",
      task: {
        text: "Change one of the four numbers, or make one much bigger than the rest.",
        done: tried.changed,
        feedback: `Your column now holds ${x.map(num).join(", ")}. Every later block uses your numbers.`,
      },
    },
    {
      text: `Step 1: find the average of the numbers. Yours average to ${num(ln.mean)}, shown in the μ row of the LN agg block.`,
    },
    {
      text: "Step 2: subtract the average from every number. Now the numbers are centred: they balance around 0.",
    },
    {
      text: flat
        ? "Step 3: measure how spread out they are. Your numbers are all equal, so there is no spread at all: the standard deviation would be 0."
        : `Step 3: measure how spread out they are. This is the standard deviation, σ = ${num(ln.std)}, shown in the σ row of the LN agg block.`,
    },
    {
      text: flat
        ? `Step 4: divide by σ. Dividing by 0 is impossible, so layer norm adds a tiny ε first and divides by ${sigma(ln.std)} instead. Everything stays 0. Change one number to see the usual case.`
        : "Step 4: divide every number by σ. Now the spread is exactly 1, however big or small your numbers were. Try the ×10 button to check.",
      task: {
        text: "Press “×10 my numbers” and watch your column in the Normalized block.",
        done: tried.scaled,
        feedback: "Your Normalized column didn’t change. Making every number 10 times bigger also makes σ 10 times bigger, so dividing cancels it out.",
      },
    },
    {
      text: "Step 5: the model then stretches the result with γ and shifts it with β. It learns these two dials in training. Drag them to see what they do.",
      task: {
        text: "Drag the γ and β sliders.",
        done: tried.dials,
        feedback:
          `With γ = ${num(gamma)}, every bar is multiplied by ${num(gamma)}` +
          (beta === 0
            ? ". β is still 0, so nothing moves up or down yet."
            : `, then moved ${beta > 0 ? "up" : "down"} by ${num(Math.abs(beta))}.`) +
          " Compare the Normalized and Layer norm output blocks.",
      },
    },
    {
      text: `That’s all of layer norm, and every token gets it separately. GPT-2 does the same with 768 numbers per token instead of ${x.length}.`,
    },
  ];
}

export function NormSteps({ guideStep, setGuide, setGuideStep, sentenceTokens }: LessonProps) {
  const tokens = useMemo(() => {
    const words = (sentenceTokens ?? []).map((t) => t.trim()).filter(Boolean).slice(0, 4);
    return words.length >= 2 ? words : ["the", "cat", "sat", "on"];
  }, [sentenceTokens]);
  const [x, setX] = useState(START);
  const [drafts, setDrafts] = useState(START.map(String));
  const [gamma, setGamma] = useState(1);
  const [beta, setBeta] = useState(0);
  const ln = useMemo(() => layerNorm(x, gamma, beta), [x, gamma, beta]);
  const step = Math.min(guideStep, CHUNKS.length - 1);
  const [scaled, setScaled] = useState(false);
  const tried = { changed: x.join() !== START.join(), scaled, dials: gamma !== 1 || beta !== 0 };

  useEffect(() => {
    setGuide({ steps: texts(x, ln, tried, gamma, beta) }, true);
  }, [x, ln, tried.changed, tried.scaled, tried.dials, gamma, beta, setGuide]);

  useEffect(() => () => setGuide(null), [setGuide]);

  function setValue(index: number, text: string) {
    setDrafts(drafts.map((draft, i) => (i === index ? text : draft)));
    const value = Number(text);
    if (text.trim() !== "" && Number.isFinite(value)) setX(x.map((item, i) => (i === index ? value : item)));
  }

  function replace(next: number[]) {
    const rounded = next.map((value) => Math.round(value * 100) / 100);
    setX(rounded);
    setDrafts(rounded.map(String));
  }

  const squares = ln.centered.map((value) => value * value);

  return (
    <div className="ln">
      <div className="ln-inputs">
        <span>Your token’s numbers</span>
        {drafts.map((draft, i) => (
          <input
            key={i}
            type="number"
            step="any"
            value={draft}
            aria-label={`Number ${i + 1}`}
            onChange={(event) => setValue(i, event.target.value)}
            onBlur={() => setDrafts(x.map(String))}
          />
        ))}
        <button type="button" onClick={() => replace(START)}>
          Reset
        </button>
      </div>

      <div className="ln-chunks" role="tablist" aria-label="Steps">
        {CHUNKS.map((chunk, i) => (
          <button key={chunk} type="button" role="tab" aria-selected={i === step} onClick={() => setGuideStep(i)}>
            {i > 0 && i < CHUNKS.length - 1 ? `${i}. ` : ""}
            {chunk}
          </button>
        ))}
      </div>

      <LNScene step={step} x={x} gamma={gamma} beta={beta} tokens={tokens} />

      <div className="ln-stage" key={step}>

        {step === 1 && (
          <>
            <p className="ln-calc">
              ({x.map(num).join(" + ")}) ÷ {x.length} = <b>{num(ln.mean)}</b>
            </p>
          </>
        )}

        {step === 2 && (
          <>
            <p className="ln-calc">
              {x.map((value, i) => (
                <span key={i}>
                  {num(value)} − {num(ln.mean)} = <b>{num(ln.centered[i])}</b>
                </span>
              ))}
            </p>
          </>
        )}

        {step === 3 && (
          <>
            <p className="ln-calc">
              <span>square each: {squares.map(num).join(", ")}</span>
              <span>average: {num(ln.variance)}</span>
              <span>
                square root: σ = <b>{sigma(ln.std)}</b>
              </span>
            </p>
          </>
        )}

        {step === 4 && (
          <>
            <p className="ln-calc">
              {ln.centered.map((value, i) => (
                <span key={i}>
                  {num(value)} ÷ {sigma(ln.std)} = <b>{num(ln.normalized[i])}</b>
                </span>
              ))}
            </p>
            <div className="ln-try">
              <button
                type="button"
                onClick={() => {
                  replace(x.map((value) => value * 10));
                  setScaled(true);
                }}
              >
                ×10 my numbers
              </button>
              <button type="button" onClick={() => replace(x.map((value) => value / 10))}>
                ÷10 my numbers
              </button>
              <span>The Normalized block won’t change.</span>
            </div>
          </>
        )}

        {step === 5 && (
          <>
            <div className="ln-dials">
              <label>
                <span>
                  γ stretch <b>{num(gamma)}</b>
                </span>
                <input type="range" min={0} max={3} step={0.1} value={gamma} onChange={(e) => setGamma(Number(e.target.value))} />
              </label>
              <label>
                <span>
                  β shift <b>{num(beta)}</b>
                </span>
                <input type="range" min={-2} max={2} step={0.1} value={beta} onChange={(e) => setBeta(Number(e.target.value))} />
              </label>
            </div>
            <p className="ln-calc">
              <span>
                each number × {num(gamma)} + {num(beta)}
              </span>
            </p>
          </>
        )}

        {step === 6 && (
          <div className="ln-recap">
            <p className="ln-flow">
              <span>your numbers</span>→<span className="c1">− average</span>→<span className="c2">÷ spread σ</span>→
              <span className="c3">× γ + β</span>
            </p>
            <p className="ln-formula">
              LN(x) = <span className="c3">γ ×</span> <span className="c1">(x − μ)</span> <span className="c2">÷ √(σ² + ε)</span>{" "}
              <span className="c3">+ β</span>
            </p>
            <p className="ln-small">
              ε is a tiny number (0.00001) so the maths never divides by zero, which would happen if all of a token’s numbers
              were equal.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
