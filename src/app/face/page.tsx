"use client";

import { useEffect, useRef, useState } from "react";
import * as faceapi from "face-api.js";

export default function FaceRecognitionPage() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [label, setLabel] = useState("loading...");

  useEffect(() => {
    const start = async () => {
      // 1️⃣ Load models
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri("/models"),
        faceapi.nets.faceLandmark68Net.loadFromUri("/models"),
        faceapi.nets.faceRecognitionNet.loadFromUri("/models"),
      ]);

      // 2️⃣ Start webcam
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: true,
        });
        if (videoRef.current) videoRef.current.srcObject = stream;
      } catch (err) {
        console.error("Camera permission denied", err);
        setLabel("Camera not available");
        return;
      }

      // 3️⃣ Load known faces
      const labeledDescriptors = await loadKnownFaces();
      const matcher = new faceapi.FaceMatcher(labeledDescriptors, 0.6);

      // 4️⃣ Detection loop
      const detectFaces = async () => {
        if (!videoRef.current || videoRef.current.readyState !== 4) {
          requestAnimationFrame(detectFaces);
          return;
        }

        // Canvas тохируулах
        if (canvasRef.current) {
          canvasRef.current.width = videoRef.current.videoWidth;
          canvasRef.current.height = videoRef.current.videoHeight;
        }

        // Detection
        const detection = await faceapi
          .detectSingleFace(
            videoRef.current,
            new faceapi.TinyFaceDetectorOptions({
              inputSize: 32, // square 32x32 input
              scoreThreshold: 0.5,
            })
          )
          .withFaceLandmarks()
          .withFaceDescriptor();

        const context = canvasRef.current?.getContext("2d");
        if (context && canvasRef.current) {
          context.clearRect(
            0,
            0,
            canvasRef.current.width,
            canvasRef.current.height
          );
        }

        if (detection) {
          const bestMatch = matcher.findBestMatch(detection.descriptor);
          setLabel(bestMatch.label);

          if (canvasRef.current) {
            const resized = faceapi.resizeResults(detection, {
              width: canvasRef.current.width,
              height: canvasRef.current.height,
            });
            faceapi.draw.drawDetections(canvasRef.current, resized);
            faceapi.draw.drawFaceLandmarks(canvasRef.current, resized);
          }
        } else {
          setLabel("no face");
        }

        requestAnimationFrame(detectFaces);
      };

      detectFaces();
    };

    start();
  }, []);

  // Load known faces
  const loadKnownFaces = async () => {
    const images = ["me1.jpg", "me2.jpg"];
    const descriptors = [];

    for (const imgName of images) {
      const img = await faceapi.fetchImage(`/known/${imgName}`);
      const det = await faceapi
        .detectSingleFace(img)
        .withFaceLandmarks()
        .withFaceDescriptor();

      if (det) descriptors.push(det.descriptor);
    }

    return [new faceapi.LabeledFaceDescriptors("Ulsbold", descriptors)];
  };

  return (
    <div className="flex flex-col items-center gap-4 p-6">
      <div className="relative">
        <video
          ref={videoRef}
          autoPlay
          muted
          width={320}
          height={240}
          className="rounded-xl border"
        />
        <canvas
          ref={canvasRef}
          className="absolute top-0 left-0"
          style={{ width: 320, height: 240 }}
        />
      </div>
      <div className="text-lg font-bold">
        Result: <span className="text-blue-600">{label}</span>
      </div>
    </div>
  );
}
