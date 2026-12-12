import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

env.allowLocalModels = false;

env.useBrowserCache = true;

let transcriber = null;

export async function loadWhisper(onProgress = () => {}) {

  if (transcriber) return transcriber;

  transcriber = await pipeline(

    "automatic-speech-recognition",

    "onnx-community/whisper-tiny",

    {

      device: "wasm",

      progress_callback: onProgress

    }

  );

  return transcriber;

}

export async function transcribeAudio(audioFile, onProgress = () => {}) {

  const whisper = await loadWhisper(onProgress);

  const audioURL = URL.createObjectURL(audioFile);

  try {

    const result = await whisper(audioURL, {

      return_timestamps: true,

      chunk_length_s: 30,

      stride_length_s: 5

    });

    return result;

  } finally {

    URL.revokeObjectURL(audioURL);

  }

}