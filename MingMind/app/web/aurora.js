/* 等距方格与逐字显影：静止时缓存，交互期间才运行阻尼弹簧。 */
(() => {
  'use strict';

  function mountAurora() {
    const figure = document.getElementById('ink-field');
    const canvases = ['soft', 'sharp'].map((plane) => figure?.querySelector(`canvas[data-plane="${plane}"]`));
    if (!figure || canvases.some((canvas) => !canvas?.getContext('2d')) || figure.dataset.auroraReady) return;
    figure.dataset.auroraReady = 'true';

    const home = document.getElementById('home-view');
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    const layers = canvases.map((canvas, index) => ({
      canvas, context: canvas.getContext('2d'), cache: document.createElement('canvas'), contrast: index ? 1 : 0.7,
    }));
    const pointer = { x: 0, y: 0, active: false, clientX: 0, clientY: 0 };
    let nodes = [];
    let edges = [];
    let marks = [];
    let glyphs = [];
    let width = 0;
    let height = 0;
    let ratio = 1;
    let step = 96;
    let frame = 0;
    let layoutFrame = 0;
    let fadeTimer = 0;
    let previousTime = 0;
    const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

    function hash(x, y) {
      const value = Math.sin(x * 127.1 + y * 311.7 + 19.6) * 43758.5453;
      return value - Math.floor(value);
    }

    function visibility(x, y) {
      const horizontal = Math.abs(x / width - 0.5) * 2;
      const lower = clamp((y / height - 0.52) / 0.48, 0, 1);
      return 0.12 + horizontal ** 2 * 0.5 + lower * 0.5;
    }

    function buildGrid() {
      nodes = [];
      edges = [];
      marks = [];
      const nodeMap = new Map();
      const edgeSet = new Set();
      const getNode = (x, y) => {
        const key = `${Math.round(x * 1000)}:${Math.round(y * 1000)}`;
        if (!nodeMap.has(key)) {
          const node = { x, y, dx: 0, dy: 0, vx: 0, vy: 0 };
          nodeMap.set(key, node);
          nodes.push(node);
        }
        return nodeMap.get(key);
      };
      const addEdge = (x, y, horizontal) => {
        const key = `${x}:${y}:${horizontal}`;
        if (edgeSet.has(key)) return;
        edgeSet.add(key);
        const points = Array.from({ length: 5 }, (_, index) => getNode(
          x + (horizontal ? step * index / 4 : 0),
          y + (horizontal ? 0 : step * index / 4),
        ));
        edges.push({ points, opacity: 0.04 + visibility(x + step / 2, y + step / 2) * 0.13 });
      };
      const columns = Math.ceil(width / step);
      const rows = Math.ceil(height / step);
      for (let row = -1; row <= rows; row += 1) {
        for (let column = -1; column <= columns; column += 1) {
          const x = step * (column + 0.5);
          const y = step * (row + 0.5);
          const density = 0.23 + visibility(x, y) * 0.2;
          if (hash(column, row) > density) continue;
          // 每个入选单元的宽高都使用同一 CSS 像素边长；共享边只绘制一次。
          addEdge(x, y, true);
          addEdge(x, y, false);
          addEdge(x, y + step, true);
          addEdge(x + step, y, false);
          if (marks.length < 9 && visibility(x, y) > 0.4 && hash(column + 71, row - 11) > 0.9) {
            marks.push(getNode(x, y));
          }
        }
      }
    }

    function drawNetwork(ctx, contrast) {
      ctx.clearRect(0, 0, width, height);
      ctx.lineWidth = 0.65;
      ctx.lineCap = 'round';
      for (const edge of edges) {
        const points = edge.points;
        ctx.beginPath();
        ctx.moveTo(points[0].x + points[0].dx, points[0].y + points[0].dy);
        for (let index = 1; index < points.length - 1; index += 1) {
          const current = points[index];
          const next = points[index + 1];
          ctx.quadraticCurveTo(current.x + current.dx, current.y + current.dy,
            (current.x + current.dx + next.x + next.dx) / 2,
            (current.y + current.dy + next.y + next.dy) / 2);
        }
        const last = points[points.length - 1];
        ctx.lineTo(last.x + last.dx, last.y + last.dy);
        ctx.strokeStyle = `rgba(93, 126, 176, ${edge.opacity * contrast})`;
        ctx.stroke();
      }
      for (const node of marks) {
        ctx.beginPath();
        ctx.arc(node.x + node.dx, node.y + node.dy, 2.2, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(251, 254, 255, ${contrast * 0.85})`;
        ctx.fill();
        ctx.strokeStyle = `rgba(103, 140, 194, ${contrast * 0.39})`;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }
    }

    function paint(useCache = false) {
      // 柔焦层留在原位，只重画光圈里的清晰细线。
      if (!useCache) {
        const sharp = layers[1];
        drawNetwork(sharp.context, sharp.contrast);
        return;
      }
      for (const layer of layers) {
        layer.context.setTransform(1, 0, 0, 1, 0, 0);
        layer.context.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
        layer.context.drawImage(layer.cache, 0, 0);
        layer.context.setTransform(ratio, 0, 0, ratio, 0, 0);
      }
    }

    function setGlyph(glyph) {
      const heat = clamp(glyph.heat, 0, 1);
      const lift = reducedMotion.matches ? 0 : -9.5 * heat ** 1.25;
      const tilt = reducedMotion.matches ? 0 : glyph.tilt;
      const scale = reducedMotion.matches ? 1 : 1 + heat * 0.018;
      glyph.element.style.setProperty('--glyph-lift', `${lift.toFixed(2)}px`);
      glyph.element.style.setProperty('--glyph-tilt', `${tilt.toFixed(3)}deg`);
      glyph.element.style.setProperty('--glyph-scale', scale.toFixed(4));
      glyph.element.style.setProperty('--glyph-heat', heat.toFixed(4));
    }

    function matrixFor(element) {
      let result = { a: 1, b: 0, c: 0, d: 1 };
      if (typeof DOMMatrixReadOnly === 'undefined') return result;
      for (let current = element; current; current = current.parentElement) {
        const transform = getComputedStyle(current).transform;
        if (!transform || transform === 'none') continue;
        const next = new DOMMatrixReadOnly(transform);
        result = {
          a: next.a * result.a + next.c * result.b,
          b: next.b * result.a + next.d * result.b,
          c: next.a * result.c + next.c * result.d,
          d: next.b * result.c + next.d * result.d,
        };
      }
      return result;
    }

    function measureGlyphs(bounds) {
      const previous = new Map(glyphs.map((glyph) => [glyph.element, glyph]));
      const elements = [...figure.querySelectorAll('.scene-sharp .mesh-letter')];
      const transitions = elements.map((element) => element.style.transition);
      for (const element of elements) {
        element.style.transition = 'none';
        element.style.setProperty('--glyph-lift', '0px');
        element.style.setProperty('--glyph-tilt', '0deg');
        element.style.setProperty('--glyph-scale', '1');
      }
      // 只在布局或字体变化时测量静止字框，指针运动不触发布局读取。
      glyphs = elements.map((element) => {
        const rect = element.getBoundingClientRect();
        const matrix = matrixFor(element);
        const old = previous.get(element);
        return {
          element, ...matrix,
          determinant: matrix.a * matrix.d - matrix.b * matrix.c,
          cx: (rect.left + rect.right) / 2 - bounds.left,
          cy: (rect.top + rect.bottom) / 2 - bounds.top,
          width: element.offsetWidth || rect.width,
          height: element.offsetHeight || rect.height,
          heat: old?.heat || 0, heatVelocity: old?.heatVelocity || 0,
          tilt: old?.tilt || 0, tiltVelocity: old?.tiltVelocity || 0,
        };
      });
      glyphs.forEach((glyph, index) => {
        setGlyph(glyph);
        glyph.element.getBoundingClientRect();
        glyph.element.style.transition = transitions[index];
      });
    }

    function glyphTarget(glyph) {
      if (!pointer.active || Math.abs(glyph.determinant) < 0.00001) return { heat: 0, tilt: 0 };
      const dx = pointer.x - glyph.cx;
      const dy = pointer.y - glyph.cy;
      // 将落点逆变换到每个字符自己的局部坐标，包含父水印的旋转与缩放。
      const x = (glyph.d * dx - glyph.c * dy) / glyph.determinant;
      const y = (-glyph.b * dx + glyph.a * dy) / glyph.determinant;
      const halfWidth = glyph.width / 2;
      const halfHeight = glyph.height / 2;
      const outsideX = x - clamp(x, -halfWidth, halfWidth);
      const outsideY = y - clamp(y, -halfHeight, halfHeight);
      const distance = Math.hypot(glyph.a * outsideX + glyph.c * outsideY, glyph.b * outsideX + glyph.d * outsideY);
      const reach = clamp(glyph.height * 0.46, 42, 95);
      const center = Math.hypot(x / Math.max(halfWidth, 1), y / Math.max(halfHeight, 1));
      const heat = distance < 0.5
        ? 0.8 + 0.2 * (1 - clamp(center / 1.35, 0, 1))
        : 0.68 * Math.exp(-1.7 * (distance / reach) ** 2);
      return { heat, tilt: -clamp(x / Math.max(halfWidth, 1), -1, 1) * 1.8 * heat };
    }

    function stepGlyphs(dt) {
      let moving = false;
      for (const glyph of glyphs) {
        const target = glyphTarget(glyph);
        if (reducedMotion.matches) {
          glyph.heat = target.heat;
          glyph.tilt = 0;
          glyph.heatVelocity = glyph.tiltVelocity = 0;
        } else {
          for (const [key, velocity, value] of [['heat', 'heatVelocity', target.heat], ['tilt', 'tiltVelocity', target.tilt]]) {
            glyph[velocity] = (glyph[velocity] + (value - glyph[key]) * 0.14 * dt) * 0.74 ** dt;
            glyph[key] += glyph[velocity] * dt;
            if (Math.abs(value - glyph[key]) > 0.0008 || Math.abs(glyph[velocity]) > 0.0008) moving = true;
            else { glyph[key] = value; glyph[velocity] = 0; }
          }
        }
        setGlyph(glyph);
      }
      return moving;
    }

    function stepGrid(dt) {
      let moving = false;
      let changed = false;
      const radius = step * 2.15;
      const push = step === 65 ? 7 : 10;
      for (const node of nodes) {
        let targetX = 0;
        let targetY = 0;
        if (pointer.active && !reducedMotion.matches) {
          const dx = node.x - pointer.x;
          const dy = node.y - pointer.y;
          const distance = Math.hypot(dx, dy);
          if (distance < radius) {
            const force = push * (1 - distance / radius) ** 2;
            targetX = (distance > 0.5 ? dx / distance : 0.6) * force;
            targetY = (distance > 0.5 ? dy / distance : -0.8) * force;
          }
        }
        const oldX = node.dx;
        const oldY = node.dy;
        if (reducedMotion.matches) {
          node.dx = node.dy = node.vx = node.vy = 0;
        } else {
          node.vx = (node.vx + (targetX - node.dx) * 0.12 * dt) * 0.76 ** dt;
          node.vy = (node.vy + (targetY - node.dy) * 0.12 * dt) * 0.76 ** dt;
          node.dx += node.vx * dt;
          node.dy += node.vy * dt;
          if (Math.abs(targetX - node.dx) + Math.abs(targetY - node.dy) + Math.abs(node.vx) + Math.abs(node.vy) > 0.018) moving = true;
          else { node.dx = targetX; node.dy = targetY; node.vx = node.vy = 0; }
        }
        if (Math.abs(oldX - node.dx) + Math.abs(oldY - node.dy) > 0.0001) changed = true;
      }
      return { moving, changed };
    }

    function animate(time) {
      frame = 0;
      const dt = previousTime ? clamp((time - previousTime) / 16.667, 0.5, 2) : 1;
      previousTime = time;
      const grid = stepGrid(dt);
      const lettersMoving = stepGlyphs(dt);
      if (grid.changed) paint(!pointer.active && !grid.moving);
      if (grid.moving || lettersMoving) frame = requestAnimationFrame(animate);
      else previousTime = 0;
    }

    function wake() {
      if (!frame) frame = requestAnimationFrame(animate);
    }

    function layout() {
      layoutFrame = 0;
      const bounds = figure.getBoundingClientRect();
      if (!bounds.width || !bounds.height) return;
      const nextStep = bounds.width < 720 ? 65 : 96;
      const nextRatio = Math.min(window.devicePixelRatio || 1, 1.5, Math.sqrt(2200000 / (bounds.width * bounds.height)));
      if (bounds.width !== width || bounds.height !== height || nextRatio !== ratio || step !== nextStep) {
        width = bounds.width;
        height = bounds.height;
        ratio = nextRatio;
        step = nextStep;
        figure.dataset.gridStep = String(step);
        buildGrid();
        for (const layer of layers) {
          layer.canvas.width = layer.cache.width = Math.round(width * ratio);
          layer.canvas.height = layer.cache.height = Math.round(height * ratio);
          layer.context.setTransform(ratio, 0, 0, ratio, 0, 0);
          const cached = layer.cache.getContext('2d');
          cached.setTransform(ratio, 0, 0, ratio, 0, 0);
          drawNetwork(cached, layer.contrast);
        }
        paint(true);
      }
      measureGlyphs(bounds);
      if (pointer.active) {
        pointer.x = pointer.clientX - bounds.left;
        pointer.y = pointer.clientY - bounds.top;
      }
      wake();
    }

    function requestLayout() {
      if (!layoutFrame) layoutFrame = requestAnimationFrame(layout);
    }

    function hideSpot() {
      clearTimeout(fadeTimer);
      fadeTimer = 0;
      pointer.active = false;
      figure.classList.remove('is-revealing');
      wake();
    }

    function showSpot(event) {
      if (home && (home.hidden || home.getAttribute('aria-hidden') === 'true' || !home.getClientRects().length)) {
        if (pointer.active) hideSpot();
        return;
      }
      const bounds = figure.getBoundingClientRect();
      const x = event.clientX - bounds.left;
      const y = event.clientY - bounds.top;
      if (!bounds.width || !bounds.height || x < 0 || y < 0 || x > bounds.width || y > bounds.height) {
        if (pointer.active) hideSpot();
        return;
      }
      clearTimeout(fadeTimer);
      fadeTimer = 0;
      Object.assign(pointer, { x, y, clientX: event.clientX, clientY: event.clientY, active: true });
      figure.style.setProperty('--spot-x', `${x.toFixed(1)}px`);
      figure.style.setProperty('--spot-y', `${y.toFixed(1)}px`);
      figure.classList.add('is-revealing');
      wake();
    }

    window.addEventListener('pointermove', showSpot, { passive: true });
    window.addEventListener('pointerdown', showSpot, { passive: true });
    window.addEventListener('pointerup', (event) => {
      if (event.pointerType !== 'mouse') {
        clearTimeout(fadeTimer);
        fadeTimer = setTimeout(hideSpot, reducedMotion.matches ? 180 : 800);
      }
    }, { passive: true });
    window.addEventListener('pointercancel', hideSpot, { passive: true });
    document.documentElement.addEventListener('pointerleave', (event) => {
      // 轻触后的离开事件由抬手计时器处理，让光圈短暂停留。
      if (event.pointerType !== 'touch') hideSpot();
    }, { passive: true });
    window.addEventListener('blur', hideSpot);
    window.addEventListener('scroll', hideSpot, { passive: true });
    document.addEventListener('visibilitychange', () => { if (document.hidden) hideSpot(); });
    if (reducedMotion.addEventListener) reducedMotion.addEventListener('change', wake);
    else reducedMotion.addListener(wake);
    if ('ResizeObserver' in window) new ResizeObserver(requestLayout).observe(figure);
    window.addEventListener('resize', requestLayout, { passive: true });
    if (document.fonts?.ready) document.fonts.ready.then(requestLayout);
    layout();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountAurora, { once: true });
  else mountAurora();
})();
