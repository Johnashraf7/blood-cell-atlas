const tensors = new Map();

function weights(encoded) {
  if (!tensors.has(encoded)) {
    const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
    tensors.set(encoded, new Float32Array(bytes.buffer));
  }
  return tensors.get(encoded);
}

export function forward(layer, input) {
  const [operation, arg1, arg2, arg3] = layer;
  const {data, channels, height, width} = input;
  const area = height * width;
  const result = (values, c = channels, h = height, w = width) =>
    ({data: values, channels: c, height: h, width: w});
  if (operation === "chain") return arg1.reduce((value, step) => forward(step, value), input);
  if (operation === "residual") {
    const skip = forward(arg1, input).data;
    return result(data.map((value, i) => Math.max(0, value + skip[i])));
  }
  if (operation === "identity") return input;
  if (operation === "flatten") return result(data, data.length, 1, 1);
  if (operation === "relu") return result(data.map(value => Math.max(value, 0)));
  if (operation === "gelu") {
    return result(data.map(x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)))));
  }
  if (operation === "affine") {
    const scale = weights(arg1), offset = weights(arg2);
    return result(data.map((x, i) => x * scale[Math.floor(i / area)] + offset[Math.floor(i / area)]));
  }
  if (operation === "dense") {
    const matrix = weights(arg2), bias = weights(arg3);
    const output = new Float32Array(arg1);
    for (let row = 0; row < arg1; row++) {
      let value = bias[row];
      for (let i = 0; i < data.length; i++) value += data[i] * matrix[row * data.length + i];
      output[row] = value;
    }
    return result(output, arg1, 1, 1);
  }
  if (operation === "conv") {
    const matrix = weights(arg2), bias = weights(arg3);
    const output = new Float32Array(arg1 * area);
    for (let oc = 0; oc < arg1; oc++) {
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        let value = bias[oc];
        for (let ic = 0; ic < channels; ic++) {
          const index = (oc * channels + ic) * 9;
          for (let dy = -1; dy <= 1; dy++) {
            if (y + dy < 0 || y + dy >= height) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (x + dx < 0 || x + dx >= width) continue;
              value += data[ic * area + (y + dy) * width + x + dx] * matrix[index + 3 * (dy + 1) + dx + 1];
            }
          }
        }
        output[oc * area + y * width + x] = value;
      }
    }
    return result(output, arg1);
  }
  if (operation === "pool") {
    const h = height >> 1, w = width >> 1;
    const output = new Float32Array(channels * h * w);
    for (let c = 0; c < channels; c++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = c * area + y * 2 * width + x * 2;
      output[c * h * w + y * w + x] = Math.max(data[i], data[i + 1], data[i + width], data[i + width + 1]);
    }
    return result(output, channels, h, w);
  }
  if (operation === "average") {
    const output = new Float32Array(channels);
    for (let c = 0; c < channels; c++) {
      for (let i = 0; i < area; i++) output[c] += data[c * area + i] / area;
    }
    return result(output, channels, 1, 1);
  }
  throw new Error("Unknown operation " + operation);
}

export function predict(graph, data) {
  const logits = Array.from(forward(graph, {data, channels: 3, height: 28, width: 28}).data);
  const exp = logits.map(value => Math.exp(value - Math.max(...logits)));
  const total = exp.reduce((sum, value) => sum + value, 0);
  return exp.map(value => value / total);
}
