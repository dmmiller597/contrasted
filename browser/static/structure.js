export class Backbone {
  constructor(canvas, reset) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.trace = [];
    this.radius = 1;
    this.reset();
    reset.addEventListener("click", () => this.reset());
    this.observer = new ResizeObserver(() => this.draw());
    this.observer.observe(canvas);

    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      this.drag = {id: event.pointerId, x: event.clientX, y: event.clientY};
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      if (event.pointerId !== this.drag?.id) return;
      this.yaw += (event.clientX - this.drag.x) * .014;
      this.pitch += (event.clientY - this.drag.y) * .014;
      this.drag.x = event.clientX;
      this.drag.y = event.clientY;
      this.draw();
    });
    canvas.addEventListener("lostpointercapture", () => { this.drag = null; });
    canvas.addEventListener("keydown", event => {
      const rotation = {ArrowLeft: [-.16, 0], ArrowRight: [.16, 0], ArrowUp: [0, -.16], ArrowDown: [0, .16]};
      if (!(event.key in rotation)) return;
      event.preventDefault();
      this.yaw += rotation[event.key][0];
      this.pitch += rotation[event.key][1];
      this.draw();
    });
  }

  setTrace(segments) {
    const points = segments.flat();
    const center = [0, 0, 0];
    for (const point of points) point.forEach((v, i) => { center[i] += v / points.length; });
    this.trace = segments.map(segment => segment.map(point => point.map((v, i) => v - center[i])));
    this.radius = Math.max(1, ...this.trace.flat().map(point => Math.hypot(...point)));
    this.reset();
  }

  reset() {
    this.pitch = -.48;
    this.yaw = -.68;
    this.draw();
  }

  draw() {
    const canvas = this.canvas;
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const pixelsWide = Math.round(width * ratio);
    const pixelsHigh = Math.round(height * ratio);
    if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
      canvas.width = pixelsWide;
      canvas.height = pixelsHigh;
    }
    const ctx = this.context;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const cx = width / 2;
    const cy = height / 2 - 6;
    const glow = ctx.createRadialGradient(cx, cy, 1, cx, cy, width * .48);
    glow.addColorStop(0, "#234d3b");
    glow.addColorStop(1, "#0c251e");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);
    if (!this.trace.length) return;

    const scale = Math.min(width, height) * .45 / this.radius;
    const a = Math.cos(this.yaw);
    const b = Math.sin(this.yaw);
    const c = Math.cos(this.pitch);
    const d = Math.sin(this.pitch);
    const project = ([x, y, z]) => {
      const xx = a * x + b * z;
      const zz = -b * x + a * z;
      return [cx + xx * scale, cy - (c * y - d * zz) * scale, d * y + c * zz];
    };

    const lines = [];
    for (const segment of this.trace) {
      const screen = segment.map(project);
      for (let i = 0; i < screen.length; i++) {
        const first = screen[i];
        const second = screen[Math.min(i + 1, screen.length - 1)];
        lines.push({first, second, z: (first[2] + second[2]) / 2, ratio: lines.length});
      }
    }
    lines.sort((left, right) => left.z - right.z);
    ctx.lineCap = "round";
    for (const {first, second, z, ratio} of lines) {
      const depth = (z / this.radius + 1) / 2;
      const residue = ratio / Math.max(1, lines.length - 1);
      ctx.strokeStyle = "hsl(" + (169 - 99 * residue) + " 62% " + (42 + 38 * depth) + "%)";
      ctx.lineWidth = 2 + 2.5 * depth;
      ctx.beginPath();
      ctx.moveTo(first[0], first[1]);
      ctx.lineTo(second[0] + .01, second[1]);
      ctx.stroke();
    }
  }
}
