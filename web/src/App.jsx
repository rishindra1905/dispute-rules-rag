import { useState } from "react";

const EXAMPLES = [
  "What evidence wins a Visa 13.1 merchandise not received dispute?",
  "How do I respond to a Mastercard fraud chargeback?",
  "The customer says they were charged twice. What should I send?",
];
const NETWORKS = ["", "visa", "mastercard", "amex", "stripe"];

export default function App() {
  const [question, setQuestion] = useState("");
  const [network, setNetwork] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function ask(text) {
    if (loading || text.trim().length < 3) return;
    setQuestion(text);
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, network: network || null }),
      });
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      setResult(await response.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <h1>Dispute Rules Search</h1>
      <p className="lead">
        Ask what evidence a card dispute needs. Answers cite their sources. This demo searches short sample summaries,
        not the official rule books, so check the card network rules before relying on an answer.
      </p>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          ask(question);
        }}
      >
        <input
          aria-label="Question"
          value={question}
          maxLength={500}
          placeholder="What evidence wins this dispute?"
          onChange={(event) => setQuestion(event.target.value)}
        />
        <select aria-label="Card network" value={network} onChange={(event) => setNetwork(event.target.value)}>
          {NETWORKS.map((n) => (
            <option key={n} value={n}>
              {n || "auto network"}
            </option>
          ))}
        </select>
        <button type="submit" disabled={loading || question.trim().length < 3}>
          {loading ? "Searching..." : "Ask"}
        </button>
      </form>
      <div className="examples">
        {EXAMPLES.map((example) => (
          <button key={example} type="button" onClick={() => ask(example)} disabled={loading}>
            {example}
          </button>
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
      {result && (
        <section aria-live="polite">
          <h2>{result.abstained ? "No answer found" : "Answer"}</h2>
          <p className="answer">{result.answer}</p>
          <p className="meta">
            Retrieval confidence {result.confidence.toFixed(2)} · network {result.network ?? "any"} · {result.model}
          </p>
          <h2>Sources searched</h2>
          {result.sources.map((source) => (
            <details key={source.number} open={source.cited} className={source.cited ? "cited" : ""}>
              <summary>
                [{source.number}] {source.title}: {source.section}
              </summary>
              <p>{source.text}</p>
            </details>
          ))}
        </section>
      )}
    </main>
  );
}
