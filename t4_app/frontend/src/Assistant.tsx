import { useEffect, useRef, useState } from "react";
import { api, type Meta } from "./api";
import type { Selection } from "./MapView";

const ENTITY = /(MSI_[A-Z0-9]+|Z\d{2}_\d{4})/g;

/** customer tokens and site codes in an answer become links that open them on the map */
function Linked({ text, onSelect }: { text: string; onSelect: (s: Selection) => void }) {
  const parts = text.split(ENTITY);
  return (
    <>
      {parts.map((p, i) =>
        i % 2 === 1 ? (
          <button key={i} className="ent" onClick={() => onSelect({ type: p.startsWith("MSI_") ? "customer" : "site", id: p })}>{p}</button>
        ) : p)}
    </>
  );
}

type Msg = { role: "user" | "assistant"; text: string; tools?: any[]; mode?: string; note?: string };

const SUGGESTIONS = [
  "Who should we call first in Sfax?",
  "Which sites should we fix first?",
  "Which segments should marketing target?",
  "Why are customers in Tunis contacting us?",
  "If we can call 500 customers, whom should we call by value at risk?",
  "What is the network impact on churn?",
];

export default function Assistant({ meta, open, setOpen, onSelect }: { meta: Meta | null; open: boolean; setOpen: (b: boolean) => void; onSelect: (s: Selection) => void }) {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const end = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [msgs, busy]);
  useEffect(() => { if (open) input.current?.focus(); }, [open]);

  async function send(q: string) {
    const question = q.trim();
    if (!question || busy) return;
    const next = [...msgs, { role: "user" as const, text: question }];
    setMsgs(next); setText(""); setBusy(true);
    try {
      const r = await api.ask(next.map(({ role, text }) => ({ role, text })));
      setMsgs([...next, { role: "assistant", text: r.reply, tools: r.tools, mode: r.mode, note: r.note }]);
    } catch (e: any) {
      setMsgs([...next, { role: "assistant", text: `The assistant did not answer: ${e.message}. Try again in a moment.` }]);
    } finally { setBusy(false); }
  }

  if (!open) return null;

  return (
    <section className="panel assistant" aria-label="Assistant">
      <header>
        <h2>Ask CX Pulse</h2>
        <button className="close" onClick={() => setOpen(false)} aria-label="Close assistant">Close</button>
      </header>
      <p className="muted small">
        Answers come only from the app's computed tables, with their source.{" "}
        {meta?.agent.llm ? `Model: ${meta.agent.status.replace("bedrock: ", "")} on Amazon Bedrock.` : "Running on the built-in router until a Bedrock model is configured."}
      </p>
      <div className="chat" role="log">
        {msgs.length === 0 && (
          <ul className="suggest">
            {SUGGESTIONS.map((s) => <li key={s}><button onClick={() => send(s)}>{s}</button></li>)}
          </ul>
        )}
        {msgs.map((m, i) => (
          <div key={i} className={`msg ${m.role === "assistant" ? "bot" : "user"}`}>
            {m.text.split("\n").filter((l) => l.trim()).map((line, j) =>
              line.startsWith("- ") ? <p key={j} className="li"><Linked text={line.slice(2)} onSelect={onSelect} /></p>
                : <p key={j} className={line.startsWith("Source:") ? "source" : undefined}>{m.role === "assistant" ? <Linked text={line} onSelect={onSelect} /> : line}</p>)}
            {m.tools && m.tools.length > 0 && (
              <p className="tools">Used {m.tools.map((t) => t.name.replace(/_/g, " ")).join(", ")}{m.mode === "router" ? " (built-in router)" : ""}</p>
            )}
            {m.note && <p className="muted small">{m.note}</p>}
          </div>
        ))}
        {busy && <div className="msg bot typing" aria-label="Assistant is thinking"><span /><span /><span /></div>}
        <div ref={end} />
      </div>
      <form onSubmit={(e) => { e.preventDefault(); send(text); }}>
        <textarea ref={input} rows={2} value={text} placeholder="Ask about a customer token, a site, a governorate…"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(text); } }} />
        <button className="btn primary" disabled={busy || !text.trim()}>Ask</button>
      </form>
    </section>
  );
}
