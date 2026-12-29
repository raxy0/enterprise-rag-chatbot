import { useState } from "react";

export default function App() {
  const [messages, setMessages] = useState([
    { role: "assistant", text: "Ask me about the indexed company documents." },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  async function send() {
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    setMessages((m) => [...m, { role: "user", text: question }]);
    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 4 }),
      });
      const data = await res.json();
      setMessages((m) => [
        ...m,
        { role: "assistant", text: data.answer, sources: data.sources },
      ]);
    } catch {
      setMessages((m) => [
        ...m,
        { role: "assistant", text: "Backend unreachable — is it running on :8000?" },
      ]);
    } finally {
      setBusy(false);
    }
  }

  async function upload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    await fetch("/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, text }),
    });
    setMessages((m) => [
      ...m,
      { role: "assistant", text: `Indexed ${file.name}. Ask away.` },
    ]);
  }

  return (
    <main style={{ maxWidth: 720, margin: "2rem auto", fontFamily: "system-ui" }}>
      <h1>Enterprise RAG Chatbot</h1>
      <label>
        Add a document (.txt/.md): <input type="file" accept=".txt,.md" onChange={upload} />
      </label>
      <section style={{ margin: "1rem 0" }}>
        {messages.map((msg, i) => (
          <div key={i} style={{ margin: "0.75rem 0" }}>
            <strong>{msg.role === "user" ? "You" : "Bot"}:</strong> {msg.text}
            {msg.sources?.length > 0 && (
              <div style={{ color: "#555", fontSize: "0.85em" }}>
                Sources: {[...new Set(msg.sources.map((s) => s.source))].join(", ")}
              </div>
            )}
          </div>
        ))}
      </section>
      <div style={{ display: "flex", gap: "0.5rem" }}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder="e.g. How many days of annual leave do I get?"
          style={{ flex: 1, padding: "0.5rem" }}
        />
        <button onClick={send} disabled={busy}>
          {busy ? "…" : "Send"}
        </button>
      </div>
    </main>
  );
}
