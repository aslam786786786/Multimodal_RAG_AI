"use client";

import { useState, useEffect } from "react";
import ChatInterface from "@/components/ChatInterface";
import FileUpload from "@/components/FileUpload";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

interface UploadedFile {
  taskId: string;
  fileName: string;
  modality: string;
  status: string;
  message: string;
}

export default function Home() {
  const [uploadedFiles, setUploadedFiles] = useState<UploadedFile[]>([]);
  const [sessionId] = useState(() => crypto.randomUUID());
  const [indexStats, setIndexStats] = useState<{ total_vector_count: number } | null>(null);

  // Poll index stats periodically
  useEffect(() => {
    const fetchStats = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/stats`);
        if (res.ok) {
          const data = await res.json();
          setIndexStats(data);
        }
      } catch {
        // silently ignore
      }
    };
    fetchStats();
    const interval = setInterval(fetchStats, 15000);
    return () => clearInterval(interval);
  }, []);

  // Poll task statuses for processing files
  useEffect(() => {
    const processing = uploadedFiles.filter((f) => f.status === "processing");
    if (processing.length === 0) return;

    const interval = setInterval(async () => {
      const updated = [...uploadedFiles];
      let changed = false;

      for (let i = 0; i < updated.length; i++) {
        if (updated[i].status !== "processing" || !updated[i].taskId) continue;

        try {
          const res = await fetch(
            `${API_BASE}/api/upload/status/${updated[i].taskId}`
          );
          if (res.ok) {
            const data = await res.json();
            if (data.status !== "processing") {
              updated[i] = {
                ...updated[i],
                status: data.status,
                message:
                  data.status === "completed"
                    ? `✅ Indexed: ${data.chunks_created || 0} chunks`
                    : `❌ ${data.error || "Failed"}`,
              };
              changed = true;
            }
          }
        } catch {
          // Retry next tick
        }
      }

      if (changed) setUploadedFiles(updated);
    }, 2000);

    return () => clearInterval(interval);
  }, [uploadedFiles]);

  const handleFilesUploaded = (files: UploadedFile[]) => {
    setUploadedFiles((prev) => [...prev, ...files]);
  };

  const handleClearHistory = async () => {
    try {
      await fetch(`${API_BASE}/api/chat/clear?session_id=${sessionId}`, {
        method: "POST",
      });
    } catch {
      // ignore
    }
  };

  const getFileIcon = (modality: string) => {
    switch (modality) {
      case "document": return "📄";
      case "image": return "🖼️";
      case "audio": return "🎵";
      case "video": return "🎬";
      default: return "📎";
    }
  };

  return (
    <div className="app-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <h1>🤖 Multimodal RAG Bot</h1>
          <p>Upload files & chat with your data</p>
        </div>

        <div className="sidebar-content">
          <FileUpload onFilesUploaded={handleFilesUploaded} />

          {uploadedFiles.length > 0 && (
            <div className="file-list">
              <p style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginBottom: 8, textTransform: "uppercase", letterSpacing: "0.5px", fontWeight: 600 }}>
                Uploaded Files ({uploadedFiles.length})
              </p>
              {uploadedFiles.map((file, idx) => (
                <div key={idx} className="file-item">
                  <span className="file-icon">{getFileIcon(file.modality)}</span>
                  <div className="file-info">
                    <div className="file-name">{file.fileName}</div>
                    <div className={`file-status ${file.status}`}>
                      {file.status === "processing" && "⏳ "}
                      {file.message}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          {indexStats && (
            <div className="stats-badge">
              <span className="stats-dot"></span>
              {indexStats.total_vector_count} vectors indexed
            </div>
          )}

          <button onClick={handleClearHistory} className="clear-button">
            🗑️ Clear Chat History
          </button>
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="chat-area">
        <ChatInterface sessionId={sessionId} />
      </main>
    </div>
  );
}
