/* The same seeded scene is used for the interactive invitation and printed cards.
   Coordinates are in tree heights, increasing downwards. +z points at the viewer. */
function makeWinterScene(canvas, makeCanvas, { x, top, height, density = 1, light = false }) {
  const tau = Math.PI * 2;
  const { cos, sin, min, max, pow, floor, sqrt } = Math;
  let seed = 25122026;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const noise = () => random() + random() + random() - 1.5;
  const clamp = value => max(0, min(1, value));
  const w = canvas.width, h = canvas.height;
  const ctx = canvas.getContext('2d', { alpha: false });
  const still = makeCanvas(w, h);
  const sky = still.getContext('2d');
  const foot = top + height;
  const size = height / 560;
  const px = n => max(0.7, n * size);
  function halo(c, x, y, radius, color, opacity, stretch = 1) {
    c.save();
    c.translate(x, y);
    c.scale(1, stretch);
    const grad = c.createRadialGradient(0, 0, 0, 0, 0, radius);
    grad.addColorStop(0, color);
    grad.addColorStop(0.4, color + '67');
    grad.addColorStop(1, color + '00');
    c.fillStyle = grad;
    c.globalAlpha = min(1, opacity);
    c.fillRect(-radius, -radius, 2 * radius, 2 * radius);
    c.restore();
  }
  function glint(c, x, y, radius, color) {
    c.fillStyle = color;
    c.beginPath();
    c.moveTo(x, y - radius);
    for (let i = 0; i < 4; i++) {
      const angle = tau * i / 4;
      c.quadraticCurveTo(x + radius * .08 * (cos(angle) + sin(angle)),
        y + radius * .08 * (sin(angle) - cos(angle)), x + radius * cos(angle), y + radius * sin(angle));
    }
    c.fill();
  }
  function skyfield() {
    const gradient = sky.createLinearGradient(0, 0, 0, h);
    for (const [offset, color] of [[0,'#040a20'], [.3,'#0a1b3b'], [.67,'#163766'], [1,'#060f25']]) {
      gradient.addColorStop(offset, color);
    }
    sky.fillStyle = gradient;
    sky.fillRect(0, 0, w, h);
    halo(sky, x, top + height * .58, height * .82, '#6495dc', .51);
    halo(sky, x, foot - .12 * height, .74 * height, '#88d7e6', .30, .25);
    for (let i = 0; i < 1450; i++) {
      const sx = random() * w, sy = random() * foot;
      const r = px(.3 + random() * 1.25);
      sky.fillStyle = i % 6 ? '#bddbff' : '#ffe3a4';
      sky.globalAlpha = .12 + random() * .56;
      sky.fillRect(sx, sy, r, r);
    }
    sky.globalAlpha = 1;
    // Distant snow-covered hills. Each ridge carries its own line of little firs.
    for (let level = 0; level < 3; level++) {
      const edge = foot - height * (.14 - level * .045);
      const base = u => edge + height * (.026 * sin(u / height * 6 + level * 2) +
        .035 * cos((u - x) / height * 4.2) + .006 * sin(u / height * 31 + level));
      sky.fillStyle = ['#2e4d79','#1c3862','#10284a'][level];
      sky.beginPath();
      sky.moveTo(0,h);
      for (let u = 0; u <= w + 4; u += 3) sky.lineTo(u, base(u));
      sky.lineTo(w,h);
      sky.fill();
      for (let i = 0; i < 330; i++) {
        const u = random() * w, v = base(u) + 2;
        const r = height * (.006 + random() ** 2 * (.035 + level * .032)) *
          (.43 + .8 * min(1, Math.abs(u - x) / height));
        sky.beginPath();
        sky.moveTo(u, v - r);
        for (const side of [-1,1]) {
          for (let n = 1; n <= 6; n++) {
            const b = side * n * r * .035;
            sky.lineTo(u + b, v - r + n * r / 6);
            sky.lineTo(u + b * .45, v - r + n * r / 6 - .035 * r);
          }
          sky.lineTo(u, v);
          sky.moveTo(u, v - r);
        }
        sky.fill();
      }
    }
    const snowline = sky.createLinearGradient(0, foot - height * .06, 0, h);
    snowline.addColorStop(0, '#344f7c');
    snowline.addColorStop(.32, '#172d54');
    snowline.addColorStop(1, '#08152e');
    sky.fillStyle = snowline;
    sky.beginPath();
    sky.moveTo(0, h);
    for (let u = 0; u <= w + 5; u += 4) {
      sky.lineTo(u, foot - height * (.031 + .015 * sin(u / height * 7) + .013 * cos(u / height * 5)));
    }
    sky.lineTo(w, h);
    sky.fill();
    halo(sky, x, foot, height * .72, '#99bdeb', .62, .136);
    halo(sky, x, foot + .02 * height, height * .38, '#cbeeff', .32, .06);
    halo(sky, x, foot, height * .27, '#051428', .85, .061);
    for (let i = 0; i < 1300; i++) {
      const u = x + noise() * height * .72, v = foot + (random() ** 2 - .1) * .21 * height;
      sky.fillStyle = '#ceebff';
      sky.globalAlpha = random() * .55;
      sky.fillRect(u, v, px(random() * 1.9), px(1));
    }
    sky.globalAlpha = 1;
    const bark = sky.createLinearGradient(x - height * .02, 0, x + height * .02, 0);
    bark.addColorStop(0, '#101824');
    bark.addColorStop(.52, '#543f31');
    bark.addColorStop(1, '#0d1723');
    sky.fillStyle = bark;
    sky.fillRect(x - height * .02, foot - height * .15, height * .04, height * .149);
    halo(sky, x, foot, height * .095, '#080e20', .86, .126);
  }
  skyfield();

  // Irregular whorls, swept primary boughs and paired sprays of needles.
  const colors = ['#092d36','#0c4143','#105249','#166757','#278069','#469c80',
    '#6db397','#94c9b7','#c8e4d8','#f5fff6'];
  const points = [], lamps = [], balls = [], ribbon = [];
  function branchPoint(a, r, y, sideways = 0) {
    return [cos(a) * r - sin(a) * sideways, y, sin(a) * r + cos(a) * sideways];
  }
  for (let ring = 0; ring < 15; ring++) {
    const depth = ring / 14;
    const ly = .033 + depth * .817;
    const count = 5 + floor(8 * sqrt(depth));
    const offset = random() * tau;
    for (let j = 0; j < count; j++) {
      const a = offset + (j + random() * .38) * tau / count;
      const length = (.026 + .318 * pow(depth, .94)) * (.86 + random() * .21);
      const y0 = ly + noise() * .027;
      const droop = .26 + noise() * .09, lean = noise() * .24;
      const bough = (t, side, f) => {
        const fork = f * (.32 - t * .18);
        const r = length * (t + fork * .62);
        const y = y0 + length * (droop * t + .075 * sin(t * Math.PI) - .17 * t ** 6) -
          fork * (.035 + length * .21) * (.4 + f);
        return branchPoint(a, r, y, length * (lean * t + side * fork * .74));
      };
      const sprays = 6 + floor(7 * depth);
      for (let b = 0; b < sprays; b++) {
        const t = .05 + b / sprays * .94;
        for (const side of [-1,1]) {
          const frosted = random() > .66;
          const lightness = random() * 1.7;
          const needles = light ? 6 : 10;
          for (let k = 0; k < needles; k++) {
            const f = k / needles;
            const [u,v,z] = bough(t, side, f);
            const spread = .003 + .007 * depth;
            const shade = floor(t * 2 + f * 2.35 + lightness + (frosted ? 2 * f : 0) + noise() * 1.25);
            const radius = (1.2 + random() * 1.9) * (light ? 1.3 : 1);
            points.push([u + noise() * spread, v + noise() * spread, z + noise() * spread,
              shade, radius, random()]);
          }
        }
      }
      if (ring > 1 && random() < .33) {
        balls.push([...bough(.68 + random() * .28, 1, .05), random() > .39, .76 + random() * .65]);
      }
      for (let k = 0; k < 3; k++) {
        lamps.push([...bough(.24 + random() * .75, k % 2 ? 1 : -1, random()), random() * tau,
          .52 + random() ** 3 * 1.52, random() > .27]);
      }
    }
  }
  // A continuous helix of fairy lights surrounded by a cloud of fine glitter.
  for (let i = 0; i < (light ? 1450 : 2600); i++) {
    const t = sqrt(random()), d = .068 + .842 * t;
    const a = (t * 3.46 + .37) * tau;
    const spread = i % 4 ? .0055 : .026;
    const r = .017 + .425 * t + noise() * spread;
    ribbon.push([...branchPoint(a, r, d + .025 * t * sin(a - .5) + noise() * spread),
      random() * tau, .36 + random() ** 2 * 1.95, i % 5 > 1]);
  }
  const snow = Array.from({ length: light ? 180 : 345 }, () => [random(), random(), random() ** 2, random() * tau]);
  const stars = Array.from({ length: 38 }, () => [random() * w, random() * foot, random() * tau, 1.2 + random() * 4]);
  // Small cached sprites keep gradients out of the animation loop.
  function sprite(draw, units = 64) {
    const tile = makeCanvas(units, units);
    draw(tile.getContext('2d'), units / 2);
    return tile;
  }
  const needles = colors.map(color => sprite((c, r) => {
    c.fillStyle = color;
    c.beginPath(); c.arc(r, r, r * .83, 0, tau); c.fill();
  }, 12));
  const glow = ['#ffb642','#88ccff','#fff2bc','#e2efff'].map(color =>
    sprite((c, r) => halo(c, r, r, r, color, 1)));
  const ornaments = [false, true].map(red => sprite((c, r) => {
    const grad = c.createRadialGradient(.68*r, .55*r, .04*r, r, r, r);
    const colors = red ? ['#fff4bf','#ff8882','#c52c36','#7d1023','#330f22','#f55152'] :
      ['#fffef0','#ffefa4','#ebb240','#b57926','#68401e','#ffd891'];
    [0,.16,.38,.7,.9,1].forEach((stop,i) => grad.addColorStop(stop, colors[i]));
    c.fillStyle = grad;
    c.beginPath(); c.arc(r, r, r, 0, tau); c.fill();
  }));
  function shine(tile, u, v, r, opacity) {
    ctx.globalAlpha = clamp(opacity);
    ctx.drawImage(tile, u - r, v - r, r * 2, r * 2);
  }
  function crown(t, intensity) {
    const cy = top - .012 * height;
    const r = height * .045;
    ctx.globalCompositeOperation = 'lighter';
    shine(glow[0], x, cy, r * 4.4, .45 * intensity);
    shine(glow[2], x, cy, r * 1.84, .7 * intensity);
    ctx.globalAlpha = .48 * intensity;
    glint(ctx, x, cy, r * (1.12 + .12 * sin(t * 2)), '#ffdfa3');
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = intensity;
    const facets = ['#fffedf','#f7c55f','#fff9bc','#ffdd7e','#fff6ce'];
    for (let i = 0; i < 10; i++) {
      const a = i * tau / 10, r1 = i % 2 ? r * .46 : r, r2 = i % 2 ? r : r * .46;
      ctx.fillStyle = facets[i % 5];
      ctx.beginPath();
      ctx.moveTo(x,cy);
      ctx.lineTo(x + sin(a) * r1, cy - cos(a) * r1);
      ctx.lineTo(x + sin(a + tau/10) * r2, cy - cos(a + tau/10) * r2);
      ctx.closePath();
      ctx.fill(); ctx.strokeStyle = '#ffefab'; ctx.lineWidth = px(.45); ctx.stroke();
    }
    shine(glow[2], x, cy, r * .9, .9 * intensity);
  }
  const bins = Array.from({length: 16}, () => []);
  const projected = new Float32Array(points.length * 4);
  return function draw(time, rotation, entry = 1, wave = -10) {
    const c = cos(rotation), s = sin(rotation);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(still, 0, 0);
    for (const [sx, sy, phase, r] of stars) {
      ctx.globalAlpha = .45 + .35 * sin(phase + time * 1.4);
      glint(ctx, sx, sy, px(r), '#ecf5ff');
    }
    const spark = v => max(0, 1 - 6 * Math.abs(wave - (1 - v)));
    // Project to a shallow perspective camera and bucket by depth for occlusion.
    for (const bin of bins) bin.length = 0;
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const z = p[0] * s + p[2] * c;
      const perspective = 1 + .22 * z;
      const u = p[0] * c - p[2] * s;
      const wind = max(0, (1 - entry) * (1.75 - p[1]) - p[5] * .12);
      const k = i * 4;
      projected[k] = x + height * (u * perspective + (p[5] - .5) * wind * .8);
      projected[k + 1] = top + height * (p[1] + (p[1] - .38) * z * .16 - wind * p[5] * .46);
      projected[k + 2] = px(p[4]) * perspective;
      projected[k + 3] = max(0, min(9, floor(p[3] + z * 6 + 2.5 * spark(p[1]))));
      bins[max(0,min(15,floor((z + .4) * 20)))].push(k);
    }
    ctx.globalAlpha = .84;
    for (const bin of bins) {
      for (let i = 0; i < bin.length; i++) {
        const k = bin[i], r = projected[k+2];
        ctx.drawImage(needles[projected[k+3]], projected[k] - .65*r, projected[k+1] - .65*r, 1.3*r, 1.3*r);
      }
    }
    // On the far side of the crown, only the outermost lights remain visible.
    for (const [a,b,z,red,f] of balls) {
      const depth = a*s + z*c;
      if (depth < -.014) continue;
      const u = x + (a*c - z*s) * height * (1 + .22 * depth);
      const v = top + (b + (b - .38) * depth * .16 + .017) * height;
      const r = px(5.3) * f;
      ctx.globalAlpha = clamp(entry * 3 - 1) * clamp(.4 + depth * 12);
      ctx.fillStyle = '#dab268';
      ctx.fillRect(u-r*.23, v-r*1.29, r*.46, r*.51);
      ctx.drawImage(ornaments[+red], u-r, v-r, 2*r, 2*r);
    }
    ctx.globalCompositeOperation = 'lighter';
    for (const group of [ribbon, lamps]) {
      const isLamp = group === lamps;
      for (const [a,b,z,phase,f,warm] of group) {
        const depth = a*s + z*c;
        const dx = a*c - z*s;
        const rim = Math.abs(dx) > .33 * b + .015;
        const visible = clamp(.64 + depth * 7 + (rim && !isLamp ? 1 : 0));
        if (!visible) continue;
        const u = x + dx * height * (1 + .22 * depth);
        const v = top + (b + (b - .38) * depth * .16) * height;
        const twinkle = .5 + .5 * sin(time * (1.4 + phase * .37) + phase * 7);
        const flash = pow(twinkle, 13);
        const power = ((isLamp ? .36 : .64) + twinkle * .41 + spark(b)) * visible * clamp(entry * 2.4 + b - 1.2);
        const r = px(f * (isLamp ? 1.25 : 1.17)) * (1 + .38 * flash);
        if (isLamp || f > 1.99) {
          shine(glow[warm ? 0 : 1], u, v, r * 7.4, power * (isLamp ? .36 : .12));
        }
        ctx.globalAlpha = clamp(power);
        ctx.fillStyle = warm ? '#ffce79' : '#e0f3ff';
        ctx.fillRect(u-r*.5, v-r*.5, r, r);
        if ((isLamp || f > 2.21) && f > 1.25 && flash > .35) {
          ctx.globalAlpha = clamp(power * flash);
          glint(ctx, u, v, r * (isLamp ? 2.75 : 1.8), '#fff5db');
        }
      }
    }
    crown(time, clamp(entry * 3 - 1.93));
    for (const [a,b,z,phase] of snow) {
      const u = a * w + sin(phase + time * .47) * (8 + 15 * z) * density;
      const v = ((b + time * (.013 + .048 * z)) % 1) * (h + 12) - 6;
      const r = (.43 + 1.52 * z) * density;
      if (z > .84) shine(glow[3], u, v, r * 2.4, .33);
      ctx.globalAlpha = .25 + .46 * z + .14 * cos(phase + time);
      ctx.fillStyle = '#f3faff';
      ctx.beginPath(); ctx.arc(u,v,r,0,tau); ctx.fill();
    }
    ctx.globalAlpha = 1;
  };
}
if (typeof module !== 'undefined') module.exports = makeWinterScene;
