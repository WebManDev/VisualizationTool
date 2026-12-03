import { scaledFill } from "./colors";
import { layerNorm } from "./model";

/**
 * Layer norm drawn as 3D blocks, in the spirit of bbycroft.net/llm:
 * each block is a matrix of cells (columns = tokens, rows = that token's numbers),
 * labelled with what it is. The step lights up the blocks it uses.
 */

const CELL_W = 34;
const CELL_H = 24;
const DX = 12; // how far the top and side faces lean back
const DY = -9;
const ROWS = 4;

/** Practice numbers for the other tokens; the student's own numbers fill one column. */
const OTHERS = [
  [1, 3, 2, 5],
  [4, 1, 3, 2],
  [2, 5, 1, 1],
];

type BlockId = "input" | "agg" | "norm" | "gamma" | "beta" | "out";

const ACTIVE: Record<number, BlockId[]> = {
  0: ["input"],
  1: ["input", "agg"],
  2: ["input", "agg", "norm"],
  3: ["agg", "norm"],
  4: ["agg", "norm"],
  5: ["norm", "gamma", "beta", "out"],
  6: ["input", "agg", "norm", "gamma", "beta", "out"],
};

function short(v: number) {
  const r = Math.abs(v) < 0.005 ? 0 : v;
  return (r < 0 ? "−" : "") + (Math.abs(r) >= 10 ? Math.abs(r).toFixed(0) : Math.abs(r).toFixed(1));
}

function Block({
  x,
  y,
  cells,
  label,
  caption,
  active,
  focusCol,
  showCol,
  rowLabels,
  hotRow,
  captionGap = 30,
}: {
  x: number;
  y: number;
  cells: number[][]; // [row][col]
  label: string;
  caption: [string, string?];
  active: boolean;
  focusCol?: number;
  showCol?: number; // column whose numbers are printed
  rowLabels?: string[];
  hotRow?: number;
  captionGap?: number;
}) {
  const rows = cells.length;
  const cols = cells[0].length;
  const w = cols * CELL_W;
  const h = rows * CELL_H;
  const range = Math.max(...cells.flat().map(Math.abs), 0.001);
  const cx = x + w / 2;
  return (
    <g className={active ? "lns-block on" : "lns-block"}>
      {/* top and side faces give the slab its depth */}
      <polygon className="lns-face top" points={`${x},${y} ${x + DX},${y + DY} ${x + w + DX},${y + DY} ${x + w},${y}`} />
      <polygon className="lns-face side" points={`${x + w},${y} ${x + w + DX},${y + DY} ${x + w + DX},${y + h + DY} ${x + w},${y + h}`} />
      {cells.map((row, r) =>
        row.map((v, c) => {
          const { fill, ink } = scaledFill(v, range);
          return (
            <g key={`${r}-${c}`}>
              <rect
                className={hotRow === r ? "lns-cell hot" : "lns-cell"}
                x={x + c * CELL_W}
                y={y + r * CELL_H}
                width={CELL_W}
                height={CELL_H}
                fill={fill}
              />
              {showCol === c && (
                <text className="lns-num" x={x + c * CELL_W + CELL_W / 2} y={y + r * CELL_H + CELL_H / 2 + 4} fill={ink}>
                  {short(v)}
                </text>
              )}
            </g>
          );
        }),
      )}
      {focusCol !== undefined && (
        <rect className="lns-focus" x={x + focusCol * CELL_W} y={y} width={CELL_W} height={h} />
      )}
      {rowLabels?.map((t, r) => (
        <text key={t} className={hotRow === r ? "lns-rowlabel hot" : "lns-rowlabel"} x={x - 6} y={y + r * CELL_H + CELL_H / 2 + 5}>
          {t}
        </text>
      ))}
      <g className="lns-tag">
        <rect x={cx + DX / 2 - label.length * 3.9 - 7} y={y + DY - 25} width={label.length * 7.8 + 14} height={20} rx={2} />
        <text x={cx + DX / 2} y={y + DY - 11}>
          {label}
        </text>
      </g>
      <text className="lns-caption" x={cx} y={y + h + captionGap}>
        {caption[0]}
      </text>
      {caption[1] && (
        <text className="lns-caption" x={cx} y={y + h + captionGap + 13}>
          {caption[1]}
        </text>
      )}
    </g>
  );
}

function Arrow({ d, active }: { d: string; active: boolean }) {
  return <path className={active ? "lns-arrow on" : "lns-arrow"} d={d} markerEnd="url(#lns-head)" />;
}

export function LNScene({
  step,
  x,
  gamma,
  beta,
  tokens,
}: {
  step: number;
  x: number[];
  gamma: number;
  beta: number;
  tokens: string[];
}) {
  // Columns are tokens; the student's numbers are the last column ("your token").
  const columns = [...OTHERS.slice(0, tokens.length - 1), x];
  const stats = columns.map((col) => layerNorm(col, gamma, beta));
  const focus = columns.length - 1;
  const byRow = (pick: (s: (typeof stats)[number], col: number[]) => number[]) =>
    Array.from({ length: ROWS }, (_, r) => stats.map((s, c) => pick(s, columns[c])[r]));

  const input = byRow((_, col) => col);
  const agg = [stats.map((s) => s.mean), stats.map((s) => s.std)];
  const centredOnly = step === 2 || step === 3;
  const norm = byRow((s) => (centredOnly ? s.centered : s.normalized));
  const out = byRow((s) => s.scaled);
  const gammaCol = Array.from({ length: ROWS }, () => [gamma]);
  const betaCol = Array.from({ length: ROWS }, () => [beta]);
  const on = new Set(ACTIVE[step] ?? ACTIVE[6]);

  const matW = columns.length * CELL_W;
  const matH = ROWS * CELL_H;
  const top = 182; // main row: input → normalized → output
  const X = {
    input: 40,
    norm: 40 + matW + 70,
    gamma: 40 + 2 * matW + 126,
    beta: 40 + 2 * matW + 126 + CELL_W + 44,
    out: 40 + 2 * matW + 126 + 2 * CELL_W + 100,
  };
  const aggX = X.input + matW + 22;
  const aggY = 52;
  const midY = top + matH / 2;
  const width = X.out + matW + 36;
  return (
    <svg className="lns" viewBox={`0 0 ${width} 332`} role="img" aria-label="Layer norm as blocks: input embedding, average and spread, normalized values, gamma, beta, output">
      <defs>
        <marker id="lns-head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" />
        </marker>
      </defs>

      <Block
        x={X.input}
        y={top}
        cells={input}
        label="Input embedding"
        caption={["Each column is one token,", "each row one of its numbers"]}
        captionGap={34}
        active={on.has("input")}
        focusCol={focus}
        showCol={focus}
      />
      {tokens.map((t, c) => (
        <text key={c} className={c === focus ? "lns-token you" : "lns-token"} x={X.input + c * CELL_W + CELL_W / 2} y={top + matH + 14}>
          {c === focus ? "you" : t.slice(0, 4)}
        </text>
      ))}

      <Block
        x={aggX}
        y={aggY}
        captionGap={16}
        cells={agg}
        label="LN agg: μ, σ"
        caption={["One average (μ) and one", "spread (σ) per token"]}
        active={on.has("agg")}
        focusCol={focus}
        showCol={focus}
        rowLabels={["μ", "σ"]}
        hotRow={step === 1 || step === 2 ? 0 : step === 3 || step === 4 ? 1 : undefined}
      />

      <Block
        x={X.norm}
        y={top}
        cells={norm}
        label={centredOnly ? "Centred: x − μ" : "Normalized"}
        caption={centredOnly ? ["Each number minus its", "token’s average"] : ["(x − μ) ÷ σ, one column", "at a time"]}
        active={on.has("norm")}
        focusCol={focus}
        showCol={step >= 2 ? focus : undefined}
      />

      <Block x={X.gamma} y={top} cells={gammaCol} label="γ" caption={["Learned stretch,", "one per row"]} active={on.has("gamma")} showCol={0} />
      <Block x={X.beta} y={top} cells={betaCol} label="β" caption={["Learned shift,", "one per row"]} active={on.has("beta")} showCol={0} />

      <Block
        x={X.out}
        y={top}
        cells={out}
        label="Layer norm output"
        caption={["γ × normalized + β,", "sent on to attention"]}
        active={on.has("out")}
        focusCol={focus}
        showCol={step >= 5 ? focus : undefined}
      />

      <Arrow d={`M ${X.input + matW + 16} ${midY} L ${X.norm - 8} ${midY}`} active={on.has("norm")} />
      <Arrow d={`M ${X.input + matW + 8} ${top + DY - 4} C ${X.input + matW + 8} ${aggY + 60}, ${aggX - 30} ${aggY + 24}, ${aggX - 8} ${aggY + 24}`} active={on.has("agg")} />
      <Arrow d={`M ${aggX + matW + DX + 6} ${aggY + 24} C ${X.norm + matW - 12} ${aggY + 24}, ${X.norm + matW - 12} ${aggY + 60}, ${X.norm + matW - 12} ${top + DY - 6}`} active={on.has("agg") && on.has("norm")} />
      <Arrow d={`M ${X.norm + matW + 16} ${midY} L ${X.gamma - 8} ${midY}`} active={on.has("gamma")} />
      <text className="lns-op" x={X.gamma + CELL_W + (X.beta - X.gamma - CELL_W) / 2 + DX / 2} y={midY + 5}>+</text>
      <Arrow d={`M ${X.beta + CELL_W + 16} ${midY} L ${X.out - 8} ${midY}`} active={on.has("out")} />
    </svg>
  );
}
