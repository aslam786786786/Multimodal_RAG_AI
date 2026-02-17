"use client";

import { useCallback } from "react";
import { useDropzone, FileRejection } from "react-dropzone";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const ACCEPTED_TYPES: Record<string, string[]> = {
    "application/pdf": [".pdf"],
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
    "text/plain": [".txt"],
    "text/csv": [".csv"],
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": [".pptx"],
    "image/png": [".png"],
    "image/jpeg": [".jpg", ".jpeg"],
    "audio/mpeg": [".mp3"],
    "audio/wav": [".wav"],
    "video/mp4": [".mp4"],
};

interface UploadedFile {
    taskId: string;
    fileName: string;
    modality: string;
    status: string;
    message: string;
}

interface FileUploadProps {
    onFilesUploaded: (files: UploadedFile[]) => void;
}

export default function FileUpload({ onFilesUploaded }: FileUploadProps) {
    const onDrop = useCallback(
        async (acceptedFiles: File[], rejections: FileRejection[]) => {
            if (rejections.length > 0) {
                alert(
                    `Rejected files: ${rejections.map((r) => r.file.name).join(", ")}.\nSupported: PDF, DOCX, TXT, CSV, PPTX, PNG, JPG, MP3, WAV, MP4`
                );
            }

            if (acceptedFiles.length === 0) return;

            const formData = new FormData();
            acceptedFiles.forEach((file) => formData.append("files", file));

            try {
                const res = await fetch(`${API_BASE}/api/upload/`, {
                    method: "POST",
                    body: formData,
                });

                if (!res.ok) {
                    throw new Error(`Upload failed: ${res.statusText}`);
                }

                const data = await res.json();
                const uploaded: UploadedFile[] = data.tasks.map(
                    (t: { task_id: string; file_name: string; modality: string; status: string; message: string }) => ({
                        taskId: t.task_id,
                        fileName: t.file_name,
                        modality: t.modality,
                        status: t.status,
                        message: t.message,
                    })
                );

                onFilesUploaded(uploaded);
            } catch (err) {
                console.error("Upload error:", err);
                alert("Failed to upload files. Is the backend running?");
            }
        },
        [onFilesUploaded]
    );

    const { getRootProps, getInputProps, isDragActive } = useDropzone({
        onDrop,
        accept: ACCEPTED_TYPES,
        maxSize: 50 * 1024 * 1024, // 50MB
    });

    return (
        <div
            {...getRootProps()}
            className={`dropzone ${isDragActive ? "active" : ""}`}
        >
            <input {...getInputProps()} />
            <div className="dropzone-icon">
                {isDragActive ? "📥" : "☁️"}
            </div>
            <div className="dropzone-text">
                {isDragActive ? (
                    <strong>Drop files here...</strong>
                ) : (
                    <>
                        <strong>Drag & drop files</strong> or click to browse
                    </>
                )}
            </div>
            <div className="dropzone-hint">
                PDF · DOCX · TXT · CSV · PPTX · PNG · JPG · MP3 · WAV · MP4
            </div>
        </div>
    );
}
