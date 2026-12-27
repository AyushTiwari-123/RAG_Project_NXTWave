import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

function App() {
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);

  async function send(input = question, { retry = false } = {}) {
    const text = input.trim();
    if (!text || busy) return;

    const conversation = retry ? messages.slice(0, -2) : messages;
    const history = conversation
      .filter((message) => !message.error && !message.loading)
      .map(({ role, text: content }) => ({ role, content }));
    setMessages((current) => retry
      ? [...current.slice(0, -1), { role: 'assistant', text: 'Retrying your question…', loading: true }]
      : [
          ...current,
          { role: 'user', text },
          { role: 'assistant', text: 'Searching the FinBase knowledge base…', loading: true },
        ]);
    setQuestion('');
    setBusy(true);

    try {
      const response = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: text, history }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        const error = new Error('Request failed');
        error.status = response.status;
        throw error;
      }

      setMessages((current) => [
        ...current.slice(0, -1),
        {
          role: 'assistant',
          text: result.answer || 'The assistant returned an empty answer. Please try again.',
          sources: result.sources || [],
          grounded: result.grounded,
          generationStatus: result.generation_status,
          generationError: result.generation_error,
          generationErrorCode: result.generation_error_code,
        },
      ]);
    } catch (error) {
      const failure = error.status === 503
        ? {
            title: 'Knowledge base unavailable',
            text: 'The assistant cannot search its documents right now. Please try again in a moment.',
          }
        : error.status === 422
          ? {
              title: 'Question could not be submitted',
              text: 'Please use a question between 3 and 1,500 characters, then try again.',
            }
          : error.status
            ? {
                title: 'Request could not be completed',
                text: `The assistant service returned an error (HTTP ${error.status}). Please retry in a moment.`,
              }
            : {
                title: 'Could not reach the assistant',
                text: 'The assistant service did not respond. Check that the API is running, then retry your question.',
              };
      setMessages((current) => [
        ...current.slice(0, -1),
        {
          role: 'assistant',
          ...failure,
          error: true,
        },
      ]);
    } finally {
      setBusy(false);
    }
  }

  function reset() {
    if (!busy) setMessages([]);
    setQuestion('');
  }

  return (
    <div className="layout">
      <aside>
        <div className="logo"><b>a</b> arth<span>/support</span></div>
        <label>WORKSPACE</label>
        <div className="selected">◉ &nbsp; Support assistant</div>
        <div className="privacy">◉ Answers grounded in your<br />financial documents.</div>
      </aside>
      <main>
        <header>
          <small>SUPPORT CENTER &nbsp; / &nbsp; ASSISTANT</small>
          <button className="reset" onClick={reset} disabled={busy}>＋ New conversation</button>
        </header>
        <section className="intro">
          <div className="status">● &nbsp; FINBASE KNOWLEDGE BASE</div>
          <h1>Good questions lead<br />to <em>clearer decisions.</em></h1>
          <p>Ask about products, policies, fees, and financial processes.</p>
        </section>
        {!messages.length && <div className="suggestions">
          {[
            ['What fees or charges apply?', 'Find fees and rates across the policy documents.'],
            ['What are the eligibility requirements?', 'Understand who can apply and how.'],
            ['How do repayments work?', 'Explore repayment guidance.'],
          ].map(([title, description]) => (
            <button className="suggestion" key={title} onClick={() => send(title)}>
              <span>{title}<small>{description}</small></span><i>↗</i>
            </button>
          ))}
        </div>}
        <div className="thread" aria-live="polite">
          {messages.map((message, index) => (
            <article className={`message ${message.role}${message.error ? ' error-message' : ''}`} key={index}>
              <div className="role">{message.role === 'user' ? 'YOU' : message.error ? 'REQUEST ISSUE' : 'ARTH ASSISTANT'}</div>
              {message.error && <h2>{message.title}</h2>}
              <div className="body" role={message.error ? 'alert' : undefined}>{message.text}</div>
              {message.error && messages[index - 1]?.role === 'user' && (
                <button
                  className="retry"
                  onClick={() => send(messages[index - 1].text, { retry: true })}
                  disabled={busy}
                >
                  ↻ Retry question
                </button>
              )}
              {!message.loading && message.generationStatus && (
                <div className="answer-mode">
                  {message.generationStatus === 'generated'
                    ? 'Generated with Gemini'
                    : message.generationStatus === 'not_configured'
                      ? 'Retrieved passages · Gemini key not configured'
                      : message.generationStatus === 'provider_error'
                        ? `Retrieved passages · Gemini unavailable (${message.generationError || 'provider error'}${message.generationErrorCode ? ` ${message.generationErrorCode}` : ''})`
                        : message.generationStatus === 'out_of_scope'
                          ? 'Outside FinBase document scope'
                          : message.generationStatus === 'empty_response'
                            ? 'Retrieved passages · Gemini returned no answer'
                            : 'Retrieved passages'}
                </div>
              )}
              {message.sources?.length > 0 && <div className="sources" aria-label="Supporting sources">
                {message.sources.map((source) => (
                  <details className="source" key={`${source.id}-${source.name}-${source.page}`}>
                    <summary>
                      <b>[{source.id}] {source.name}</b>
                      <small>{source.section} · page {source.page}</small>
                    </summary>
                    <p>{source.excerpt}</p>
                  </details>
                ))}
              </div>}
              {message.grounded === false && !message.loading && (
                <div className="notice">
                  {message.generationStatus === 'out_of_scope'
                    ? 'This assistant answers questions about FinBase documents.'
                    : 'Not enough evidence found in the knowledge base.'}
                </div>
              )}
            </article>
          ))}
        </div>
        <form onSubmit={(event) => { event.preventDefault(); send(); }}>
          <input
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Ask a financial question…"
            aria-label="Ask a financial question"
            disabled={busy}
          />
          <button disabled={busy || question.trim().length < 3}>{busy ? 'Searching…' : 'Ask ↗'}</button>
        </form>
        <footer>Information is retrieved from supplied documents. Verify important decisions with your provider.</footer>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
