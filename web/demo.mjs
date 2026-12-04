import {predict} from "./inference.mjs";

const byId = id => document.getElementById(id);
const status = byId("status"), scores = byId("scores"), upload = byId("upload");
const preview = byId("preview"), placeholder = byId("placeholder");
upload.disabled = true;

function clearResult() {
  preview.hidden = true;
  placeholder.hidden = false;
  scores.replaceChildren();
}

async function main() {
  const response = await fetch("./model.json");
  if (!response.ok) throw new Error("Classifier could not be loaded.");
  const {metadata, graph} = await response.json();
  const sampleButtons = [];
  let selection = 0;
  async function classify(url, selectedButton, release = false) {
    const current = ++selection;
    status.textContent = "Classifying image…";
    clearResult();
    sampleButtons.forEach(button => button.setAttribute("aria-pressed", String(button === selectedButton)));
    try {
      const source = new Image();
      source.src = url;
      await source.decode();
      if (current !== selection) return;
      if (source.naturalWidth * source.naturalHeight > 20_000_000) throw new Error("Image is too large.");
      const side = Math.min(source.naturalWidth, source.naturalHeight);
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 28;
      const context = canvas.getContext("2d", {willReadFrequently: true});
      context.fillStyle = "black";
      context.fillRect(0, 0, 28, 28);
      context.drawImage(source, Math.floor((source.naturalWidth - side) / 2),
        Math.floor((source.naturalHeight - side) / 2), side, side, 0, 0, 28, 28);
      const rgba = context.getImageData(0, 0, 28, 28).data;
      const input = new Float32Array(3 * 784);
      for (let c = 0; c < 3; c++) for (let i = 0; i < 784; i++) input[c * 784 + i] = rgba[4 * i + c] / 255;
      const result = predict(graph, input).map((p, i) => [metadata.classes[i], p]).sort((a, b) => b[1] - a[1]);
      preview.src = canvas.toDataURL();
      preview.hidden = false;
      placeholder.hidden = true;
      status.textContent = result[0][0];
      for (const [label, value] of result) {
        const row = document.createElement("div"), name = document.createElement("span");
        const percentage = document.createElement("span"), progress = document.createElement("progress");
        row.className = "score";
        name.textContent = label;
        percentage.textContent = (value * 100).toFixed(1) + "%";
        progress.max = 1;
        progress.value = value;
        progress.setAttribute("aria-label", label + " model score");
        row.append(name, percentage, progress);
        scores.append(row);
      }
    } catch {
      if (current === selection) status.textContent = "Choose a readable PNG, JPEG, or WebP image up to 20 megapixels.";
    } finally {
      if (release) URL.revokeObjectURL(url);
    }
  }
  for (const label of metadata.classes) {
    const button = document.createElement("button"), image = document.createElement("img");
    const url = "./examples/" + label.toLowerCase().replaceAll(" ", "_") + ".png";
    button.title = label;
    button.setAttribute("aria-label", "Try " + label);
    button.setAttribute("aria-pressed", "false");
    image.src = url;
    image.alt = "";
    button.append(image);
    button.onclick = () => { upload.value = ""; classify(url, button); };
    byId("samples").append(button);
    sampleButtons.push(button);
  }
  upload.disabled = false;
  upload.onchange = () => {
    const file = upload.files[0];
    if (!file) return;
    if (file.size > 8 * 1024 * 1024 || !["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      ++selection;
      clearResult();
      sampleButtons.forEach(button => button.setAttribute("aria-pressed", "false"));
      status.textContent = "Choose a PNG, JPEG, or WebP up to 8 MiB.";
      return;
    }
    classify(URL.createObjectURL(file), undefined, true);
  };
  byId("model-info").textContent = metadata.trial + " · 28 × 28 RGB · softmax scores";
  sampleButtons[4].click();
}

main().catch(() => { status.textContent = "Could not load the model. Refresh to try again."; });
