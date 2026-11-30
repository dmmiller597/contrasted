const GRID = 128;
const FINE = 1024;
const WORLD_GRID = 0.1;
const MAX_ZOOM = 85;
const COLORS = ["", "#f4c875", "#84cabf", "#c0afea"];
const RAMP = [
  [0, 22, 53, 44], [.20, 25, 93, 74], [.40, 42, 143, 111],
  [.60, 86, 184, 132], [.80, 169, 218, 144], [1, 249, 234, 152],
];
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

function pixelCanvas(canvas, context) {
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const pixelsWide = Math.round(width * ratio);
  const pixelsHigh = Math.round(height * ratio);
  if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
    canvas.width = pixelsWide;
    canvas.height = pixelsHigh;
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return {width, height};
}

function coarsen(counts, size) {
  const half = size / 2;
  const coarse = new Uint32Array(half * half);
  for (let y = 0; y < half; y++) {
    for (let x = 0; x < half; x++) {
      const i = 2 * y * size + 2 * x;
      coarse[y * half + x] = counts[i] + counts[i + 1] + counts[i + size] + counts[i + size + 1];
    }
  }
  return coarse;
}

function colorize(counts, size, ceiling) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const context = canvas.getContext("2d");
  const image = context.createImageData(size, size);
  const area = (FINE / size) ** 2;
  const denominator = Math.log1p(3 * ceiling);
  for (let i = 0; i < counts.length; i++) {
    if (!counts[i]) continue;
    const density = counts[i] / area;
    const value = Math.min(1, (Math.log1p(3 * density) / denominator) ** .51);
    const stop = Math.min(RAMP.length - 2, Math.floor(value * (RAMP.length - 1)));
    const [start, ...first] = RAMP[stop];
    const [end, ...last] = RAMP[stop + 1];
    const fraction = (value - start) / (end - start);
    const offset = 4 * i;
    for (let c = 0; c < 3; c++) image.data[offset + c] = first[c] + fraction * (last[c] - first[c]);
    image.data[offset + 3] = 255;
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

function midpoint(a, b) {
  return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y)};
}

export class DomainMap {
  constructor(canvas, overview, domains, callbacks) {
    this.canvas = canvas;
    this.overview = overview;
    this.context = canvas.getContext("2d");
    this.overviewContext = overview.getContext("2d");
    this.domains = domains;
    this.callbacks = callbacks;
    this.camera = {x: .5, y: .5, zoom: 1};
    this.mode = "density";
    this.selected = null;
    this.hovered = null;
    this.frame = null;
    this.pointers = new Map();
    this.cells = Array.from({length: GRID * GRID}, () => []);
    for (const domain of domains) {
      this.cells[Math.floor(domain.y * GRID) * GRID + Math.floor(domain.x * GRID)].push(domain);
    }
    const fullCounts = this.histogram(domains);
    const nonzero = fullCounts.filter(n => n > 0).sort();
    this.ceiling = Math.max(2, nonzero[Math.floor(.98 * nonzero.length)] || 0);
    this.setVisible(domains, fullCounts);
    this.attach();
    this.observer = new ResizeObserver(() => this.schedule());
    this.observer.observe(canvas);
  }

  histogram(domains) {
    const counts = new Uint32Array(FINE * FINE);
    for (const {x, y} of domains) counts[Math.floor(y * FINE) * FINE + Math.floor(x * FINE)]++;
    return counts;
  }

  setVisible(domains, counts = this.histogram(domains)) {
    this.visible = new Set(domains);
    this.bounds = null;
    if (domains.length) {
      const first = domains[0];
      const bounds = {left: first.x, right: first.x, top: first.y, bottom: first.y};
      for (const {x, y} of domains) {
        bounds.left = Math.min(bounds.left, x);
        bounds.right = Math.max(bounds.right, x);
        bounds.top = Math.min(bounds.top, y);
        bounds.bottom = Math.max(bounds.bottom, y);
      }
      this.bounds = bounds;
    }
    this.hovered = null;
    this.callbacks.hover(null);
    const medium = coarsen(counts, FINE);
    const coarse = coarsen(medium, FINE / 2);
    this.density = [colorize(coarse, FINE / 4, this.ceiling), colorize(medium, FINE / 2, this.ceiling),
      colorize(counts, FINE, this.ceiling)];
    this.schedule();
  }

  setMode(mode) {
    this.mode = mode;
    this.schedule();
  }

  select(domain, focus) {
    this.selected = domain;
    if (focus) this.locate(domain);
    this.schedule();
  }

  locate(domain) {
    this.camera = {x: domain.x, y: domain.y, zoom: Math.max(7, this.camera.zoom)};
    this.schedule();
  }

  fit() {
    const bounds = this.bounds;
    if (!bounds || this.visible.size === this.domains.length) {
      this.camera = {x: .5, y: .5, zoom: 1};
    } else {
      const span = Math.max(bounds.right - bounds.left, bounds.bottom - bounds.top, .025);
      this.camera = {
        x: (bounds.left + bounds.right) / 2,
        y: (bounds.top + bounds.bottom) / 2,
        zoom: clamp(.91 / span, 1, MAX_ZOOM),
      };
    }
    this.schedule();
  }

  metrics() {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    return {width, height, scale: Math.min(width, height) * .94 * this.camera.zoom};
  }

  worldPoint(x, y) {
    const {width, height, scale} = this.metrics();
    return {x: this.camera.x + (x - width / 2) / scale, y: this.camera.y + (y - height / 2) / scale};
  }

  move(dx, dy) {
    const {scale} = this.metrics();
    this.camera.x = clamp(this.camera.x - dx / scale, 0, 1);
    this.camera.y = clamp(this.camera.y - dy / scale, 0, 1);
    this.schedule();
  }

  zoom(factor, x, y) {
    const {width, height} = this.metrics();
    x ??= width / 2;
    y ??= height / 2;
    const before = this.worldPoint(x, y);
    this.camera.zoom = clamp(this.camera.zoom * factor, 1, MAX_ZOOM);
    const after = this.worldPoint(x, y);
    this.camera.x = clamp(this.camera.x + before.x - after.x, 0, 1);
    this.camera.y = clamp(this.camera.y + before.y - after.y, 0, 1);
    this.schedule();
  }

  inCells(left, top, right, bottom, visit) {
    const minX = Math.max(0, Math.floor(left * GRID));
    const minY = Math.max(0, Math.floor(top * GRID));
    const maxX = Math.min(GRID - 1, Math.floor(right * GRID));
    const maxY = Math.min(GRID - 1, Math.floor(bottom * GRID));
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        for (const domain of this.cells[y * GRID + x]) {
          if (this.visible.has(domain)) visit(domain);
        }
      }
    }
  }

  nearest(x, y) {
    const {scale} = this.metrics();
    const p = this.worldPoint(x, y);
    const radius = 11 / scale;
    let best = null;
    let distance = radius ** 2;
    this.inCells(p.x - radius, p.y - radius, p.x + radius, p.y + radius, domain => {
      const squared = (p.x - domain.x) ** 2 + (p.y - domain.y) ** 2;
      if (squared < distance) {
        best = domain;
        distance = squared;
      }
    });
    return best;
  }

  schedule() {
    if (this.frame === null) {
      this.frame = requestAnimationFrame(() => {
        this.frame = null;
        this.draw();
      });
    }
  }

  draw() {
    const ctx = this.context;
    const {width, height} = pixelCanvas(this.canvas, ctx);
    const {scale} = this.metrics();
    if (!scale) return;
    const left = width / 2 - this.camera.x * scale;
    const top = height / 2 - this.camera.y * scale;
    ctx.clearRect(0, 0, width, height);
    this.drawGrid(left, top, width, height, scale);

    if (this.mode === "density") {
      const layer = scale < 400 ? 0 : scale < 760 ? 1 : 2;
      ctx.imageSmoothingEnabled = this.camera.zoom < 5;
      ctx.drawImage(this.density[layer], left, top, scale, scale);
    }
    if (this.mode === "points" || this.camera.zoom >= 4) {
      const density = this.mode === "density";
      const size = this.camera.zoom >= 4 ? 2.7 : 1.65;
      const plot = Array.from({length: 4}, () => []);
      this.inCells(-left / scale, -top / scale, (width - left) / scale, (height - top) / scale, domain => {
        plot[domain.classId].push(domain);
      });
      ctx.globalAlpha = density ? .67 : .77;
      for (let classId = 1; classId <= 3; classId++) {
        ctx.fillStyle = density ? "#b9e4b9" : COLORS[classId];
        for (const {x, y} of plot[classId]) ctx.fillRect(left + x * scale - size / 2, top + y * scale - size / 2, size, size);
      }
      ctx.globalAlpha = 1;
    }

    if (this.selected && this.visible.has(this.selected)) this.mark(this.selected, left, top, scale, true);
    if (this.hovered && this.hovered !== this.selected) this.mark(this.hovered, left, top, scale, false);
    this.drawOverview(width, height, scale);
    this.callbacks.zoom(this.camera.zoom);
  }

  drawGrid(left, top, width, height, scale) {
    const ctx = this.context;
    const spacing = WORLD_GRID * scale * (this.camera.zoom >= 5 ? .2 : 1);
    ctx.beginPath();
    for (let x = left % spacing; x < width; x += spacing) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (let y = top % spacing; y < height; y += spacing) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.strokeStyle = "#20392f";
    ctx.lineWidth = .65;
    ctx.stroke();
  }

  mark(domain, left, top, scale, selected) {
    const ctx = this.context;
    const x = left + domain.x * scale;
    const y = top + domain.y * scale;
    ctx.beginPath();
    ctx.arc(x, y, selected ? 8 : 5, 0, 2 * Math.PI);
    ctx.strokeStyle = selected ? "#f4ebac" : "#e4f4dc";
    ctx.lineWidth = selected ? 1.7 : 1.15;
    ctx.stroke();
    if (selected) {
      ctx.beginPath();
      ctx.arc(x, y, 2.4, 0, 2 * Math.PI);
      ctx.fillStyle = "#f4ebac";
      ctx.fill();
    }
  }

  drawOverview(mapWidth, mapHeight, mapScale) {
    const ctx = this.overviewContext;
    const {width, height} = pixelCanvas(this.overview, ctx);
    const size = Math.min(width, height);
    const x = (width - size) / 2;
    const y = (height - size) / 2;
    this.overviewBounds = {x, y, size};
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(this.density[0], x, y, size, size);
    const halfW = mapWidth / mapScale / 2;
    const halfH = mapHeight / mapScale / 2;
    const left = Math.max(0, this.camera.x - halfW);
    const top = Math.max(0, this.camera.y - halfH);
    const right = Math.min(1, this.camera.x + halfW);
    const bottom = Math.min(1, this.camera.y + halfH);
    ctx.strokeStyle = "#c2e1b899";
    ctx.lineWidth = 1;
    ctx.strokeRect(x + left * size + .5, y + top * size + .5, (right - left) * size - 1, (bottom - top) * size - 1);
  }

  attach() {
    const canvas = this.canvas;
    const position = event => {
      const box = canvas.getBoundingClientRect();
      return {x: event.clientX - box.left, y: event.clientY - box.top};
    };
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      const p = position(event);
      const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
      this.zoom(Math.exp(clamp(-event.deltaY * units * .0023, -.65, .65)), p.x, p.y);
    }, {passive: false});
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      this.pointers.set(event.pointerId, position(event));
      this.tap = this.pointers.size === 1 ? position(event) : null;
      this.hovered = null;
      this.callbacks.hover(null);
      this.schedule();
    });
    canvas.addEventListener("pointermove", event => {
      const point = position(event);
      if (this.pointers.has(event.pointerId)) {
        const before = [...this.pointers.values()];
        this.pointers.set(event.pointerId, point);
        if (this.pointers.size === 1) {
          if (this.tap && Math.hypot(point.x - this.tap.x, point.y - this.tap.y) < 4) {
            this.pointers.set(event.pointerId, before[0]);
            return;
          }
          this.tap = null;
          this.move(point.x - before[0].x, point.y - before[0].y);
        } else {
          const old = midpoint(...before);
          const now = midpoint(...this.pointers.values());
          if (old.distance > 0 && now.distance > 0) this.zoom(now.distance / old.distance, old.x, old.y);
          this.move(now.x - old.x, now.y - old.y);
        }
      } else if (!this.pointers.size) {
        this.hovered = this.nearest(point.x, point.y);
        this.callbacks.hover(this.hovered, point);
        this.schedule();
      }
    });
    canvas.addEventListener("pointerup", event => {
      const point = position(event);
      const click = this.tap && Math.hypot(point.x - this.tap.x, point.y - this.tap.y) < 5;
      this.pointers.delete(event.pointerId);
      this.tap = null;
      if (click) {
        const domain = this.nearest(point.x, point.y);
        if (domain) this.callbacks.select(domain);
      }
    });
    canvas.addEventListener("lostpointercapture", event => {
      this.pointers.delete(event.pointerId);
      if (this.pointers.size === 0) this.tap = null;
    });
    canvas.addEventListener("pointerleave", () => {
      this.hovered = null;
      this.callbacks.hover(null);
      this.schedule();
    });
    canvas.addEventListener("keydown", event => {
      const actions = {
        "+": () => this.zoom(1.5), "=": () => this.zoom(1.5), "-": () => this.zoom(1 / 1.5),
        Home: () => this.fit(),
        ArrowLeft: () => this.move(65, 0), ArrowRight: () => this.move(-65, 0),
        ArrowUp: () => this.move(0, 65), ArrowDown: () => this.move(0, -65),
      };
      if (actions[event.key]) {
        event.preventDefault();
        actions[event.key]();
      }
    });
    this.overview.parentElement.addEventListener("click", event => {
      if (!this.overviewBounds) return;
      if (event.detail === 0) {
        this.fit();
        return;
      }
      const box = this.overview.getBoundingClientRect();
      const {x, y, size} = this.overviewBounds;
      this.camera.x = clamp((event.clientX - box.left - x) / size, 0, 1);
      this.camera.y = clamp((event.clientY - box.top - y) / size, 0, 1);
      this.schedule();
    });
  }
}
