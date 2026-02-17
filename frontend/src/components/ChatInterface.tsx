"use client";

import { useState, useRef, useEffect, FormEvent } from "react";
import MessageBubble from "./MessageBubble";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

interface Source {
    file_name: string;
    page_number?: number;
    modality: string;
    score: number;
    text_preview: string;
}

interface Message {
    role: "user" | "assistant";
    content: string;
    citations?: string[];
    sources?: Source[];
}

interface ChatInterfaceProps {
    sessionId: string;
}

export default function ChatInterface({ sessionId }: ChatInterfaceProps) {
    const [messages, setMessages] = useState<Message[]>([]);
    const [input, setInput] = useState("");
    const [isLoading, setIsLoading] = useState(false);
    const [streamingContent, setStreamingContent] = useState("");
    const messagesEndRef = useRef<HTMLDivElement>(null);
    const inputRef = useRef<HTMLTextAreaElement>(null);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    };

    useEffect(() => {
        scrollToBottom();
    }, [messages, streamingContent]);

    const handleSubmit = async (e: FormEvent) => {
        e.preventDefault();
        const query = input.trim();
        if (!query || isLoading) return;

        // Add user message
        const userMessage: Message = { role: "user", content: query };
        setMessages((prev) => [...prev, userMessage]);
        setInput("");
        setIsLoading(true);
        setStreamingContent("");

        try {
            const response = await fetch(`${API_BASE}/api/chat`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    query,
                    session_id: sessionId,
                    stream: true,
                }),
            });

            if (!response.ok) {
                throw new Error(`Chat error: ${response.statusText}`);
            }

            const reader = response.body?.getReader();
            if (!reader) throw new Error("No response stream");

            const decoder = new TextDecoder();
            let fullContent = "";
            let citations: string[] = [];
            let sources: Source[] = [];

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                const chunk = decoder.decode(value, { stream: true });
                const lines = chunk.split("\n");

                for (const line of lines) {
                    if (!line.startsWith("data: ")) continue;
                    const jsonStr = line.slice(6).trim();
                    if (!jsonStr) continue;

                    try {
                        const event = JSON.parse(jsonStr);

                        if (event.type === "token") {
                            fullContent += event.content;
                            setStreamingContent(fullContent);
                        } else if (event.type === "citations") {
                            citations = event.content || [];
                            sources = event.sources || [];
                        } else if (event.type === "done") {
                            // Finalize
                        } else if (event.type === "error") {
                            fullContent += `\n\n⚠️ Error: ${event.content}`;
                            setStreamingContent(fullContent);
                        }
                    } catch {
                        // Skip malformed JSON
                    }
                }
            }

            // Add assistant message
            const assistantMessage: Message = {
                role: "assistant",
                content: fullContent || "No response received.",
                citations,
                sources,
            };
            setMessages((prev) => [...prev, assistantMessage]);
            setStreamingContent("");
        } catch (err) {
            console.error("Chat error:", err);
            setMessages((prev) => [
                ...prev,
                {
                    role: "assistant",
                    content: `⚠️ Error: ${err instanceof Error ? err.message : "Failed to get response"}. Is the backend running?`,
                },
            ]);
            setStreamingContent("");
        } finally {
            setIsLoading(false);
            inputRef.current?.focus();
        }
    };

    const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSubmit(e as unknown as FormEvent);
        }
    };

    return (
        <>
            {/* Messages */}
            <div className="messages-container">
                {messages.length === 0 && !streamingContent && (
                    <div className="empty-state">
                        <div className="empty-state-icon">💬</div>
                        <h2>Start a Conversation</h2>
                        <p>
                            Say hi, ask a question, search the web, or upload files and
                            query your documents — I can do it all!
                        </p>
                    </div>
                )}

                {messages.map((msg, idx) => (
                    <MessageBubble
                        key={idx}
                        role={msg.role}
                        content={msg.content}
                        citations={msg.citations}
                        sources={msg.sources}
                    />
                ))}

                {streamingContent && (
                    <MessageBubble
                        role="assistant"
                        content={streamingContent}
                        isStreaming={true}
                    />
                )}

                {isLoading && !streamingContent && (
                    <div className="message assistant">
                        <div className="message-avatar">🤖</div>
                        <div className="message-content">
                            <div className="typing-indicator">
                                <span className="typing-dot" />
                                <span className="typing-dot" />
                                <span className="typing-dot" />
                            </div>
                        </div>
                    </div>
                )}

                <div ref={messagesEndRef} />
            </div>

            {/* Input */}
            <div className="chat-input-container">
                <form onSubmit={handleSubmit} className="chat-input-wrapper">
                    <textarea
                        ref={inputRef}
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyDown={handleKeyDown}
                        placeholder="Ask me anything — chat, search the web, or query your files..."
                        className="chat-input"
                        rows={1}
                        disabled={isLoading}
                    />
                    <button
                        type="submit"
                        className="send-button"
                        disabled={isLoading || !input.trim()}
                        title="Send message"
                    >
                        ➤
                    </button>
                </form>
            </div>
        </>
    );
}
