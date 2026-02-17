"use client";

import React from "react";
import ReactMarkdown from "react-markdown";

interface Source {
    file_name: string;
    page_number?: number;
    modality: string;
    score: number;
    text_preview: string;
}

interface MessageBubbleProps {
    role: "user" | "assistant";
    content: string;
    citations?: string[];
    sources?: Source[];
    isStreaming?: boolean;
}

export default function MessageBubble({
    role,
    content,
    citations,
    sources,
    isStreaming,
}: MessageBubbleProps) {
    const [showSources, setShowSources] = React.useState(false);

    return (
        <div className={`message ${role}`}>
            <div className="message-avatar">
                {role === "user" ? "👤" : "🤖"}
            </div>
            <div className="message-content">
                {role === "assistant" ? (
                    <ReactMarkdown>{content}</ReactMarkdown>
                ) : (
                    <p>{content}</p>
                )}

                {isStreaming && (
                    <div className="typing-indicator">
                        <span className="typing-dot" />
                        <span className="typing-dot" />
                        <span className="typing-dot" />
                    </div>
                )}

                {citations && citations.length > 0 && (
                    <div className="citations">
                        <div
                            className="citations-title"
                            style={{ cursor: "pointer" }}
                            onClick={() => setShowSources(!showSources)}
                        >
                            📌 Sources ({citations.length}){" "}
                            <span style={{ fontSize: "0.65rem" }}>
                                {showSources ? "▼" : "▶"}
                            </span>
                        </div>
                        {citations.map((citation, idx) => (
                            <div key={idx} className="citation-item">
                                {citation}
                            </div>
                        ))}
                    </div>
                )}

                {showSources && sources && sources.length > 0 && (
                    <div style={{ marginTop: 8 }}>
                        <div className="citations-title">📋 Source Details</div>
                        {sources.map((source, idx) => (
                            <div
                                key={idx}
                                className="citation-item"
                                style={{ marginBottom: 6 }}
                            >
                                <strong>{source.file_name}</strong>
                                {source.page_number && ` — Page ${source.page_number}`}
                                &nbsp;·&nbsp;{source.modality}
                                &nbsp;·&nbsp;Score: {source.score}
                                <div
                                    style={{
                                        fontSize: "0.7rem",
                                        color: "var(--text-muted)",
                                        marginTop: 2,
                                    }}
                                >
                                    {source.text_preview}
                                </div>
                            </div>
                        ))}
                    </div>
                )}
            </div>
        </div>
    );
}
