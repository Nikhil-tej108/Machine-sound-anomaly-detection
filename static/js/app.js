// Minimal client-side recorder using MediaRecorder, sends WAV to /api/predict

let mediaStream = null;
let mediaRecorder = null;
let recordedChunks = [];

const btnStart = document.getElementById('btnStart');
const btnStop = document.getElementById('btnStop');
const recordStatus = document.getElementById('recordStatus');
const predictResult = document.getElementById('predictResult');
const fileInput = document.getElementById('fileInput');
const btnUpload = document.getElementById('btnUpload');

async function startRecording() {
  predictResult.textContent = '';
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    recordStatus.textContent = 'Mic permission denied';
    return;
  }

  recordedChunks = [];
  mediaRecorder = new MediaRecorder(mediaStream, { mimeType: 'audio/webm' });

  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) recordedChunks.push(e.data);
  };

  mediaRecorder.onstart = () => {
    recordStatus.textContent = 'Recording...';
    btnStart.disabled = true;
    btnStop.disabled = false;
  };

  mediaRecorder.onstop = async () => {
    recordStatus.textContent = 'Processing...';
    btnStart.disabled = false;
    btnStop.disabled = true;
    if (mediaStream) {
      mediaStream.getTracks().forEach(t => t.stop());
    }

    const blob = new Blob(recordedChunks, { type: 'audio/webm' });
    try {
      const wavBlob = await convertWebmToWav(blob);
      await sendAudioForPrediction(wavBlob, 'mic.wav');
    } catch (err) {
      predictResult.textContent = 'Convert/Send failed: ' + err;
      recordStatus.textContent = 'Idle';
    }
  };

  mediaRecorder.start();
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    mediaRecorder.stop();
  }
}

async function sendAudioForPrediction(blob, filename) {
  const form = new FormData();
  form.append('audio', blob, filename);
  const res = await fetch('/api/predict', {
    method: 'POST',
    body: form
  });
  const data = await res.json();
  if (!res.ok) throw (data.error || 'Server error');
  predictResult.textContent = `${data.label} (${data.score})`;
  recordStatus.textContent = 'Idle';
}

// Basic upload handler
btnUpload?.addEventListener('click', async () => {
  const file = fileInput?.files?.[0];
  if (!file) return;
  recordStatus.textContent = 'Uploading...';
  try {
    await sendAudioForPrediction(file, file.name);
  } catch (e) {
    predictResult.textContent = 'Upload failed: ' + e;
    recordStatus.textContent = 'Idle';
  }
});

btnStart?.addEventListener('click', startRecording);
btnStop?.addEventListener('click', stopRecording);

// Convert WebM/Opus to WAV (mono) using AudioContext decode
async function convertWebmToWav(webmBlob) {
  const arrayBuffer = await webmBlob.arrayBuffer();
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);

  const numChannels = 1;
  const sampleRate = audioBuffer.sampleRate;
  const length = audioBuffer.length;

  // Mixdown to mono
  const monoData = new Float32Array(length);
  for (let ch = 0; ch < audioBuffer.numberOfChannels; ch++) {
    const channelData = audioBuffer.getChannelData(ch);
    for (let i = 0; i < length; i++) {
      monoData[i] += channelData[i] / audioBuffer.numberOfChannels;
    }
  }

  // Encode to WAV PCM 16-bit
  const wavBuffer = encodeWAV(monoData, sampleRate, numChannels);
  return new Blob([wavBuffer], { type: 'audio/wav' });
}

function encodeWAV(samples, sampleRate, numChannels) {
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const buffer = new ArrayBuffer(44 + samples.length * bytesPerSample);
  const view = new DataView(buffer);

  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + samples.length * bytesPerSample, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bytesPerSample * 8, true);
  writeString(view, 36, 'data');
  view.setUint32(40, samples.length * bytesPerSample, true);
  floatTo16BitPCM(view, 44, samples);
  return buffer;
}

function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

function floatTo16BitPCM(view, offset, input) {
  for (let i = 0; i < input.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, input[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
}


