// Paint the recipient and QR locally on the same illustrated winter stationery.
function paintChristmasCard(ctx, paper, name, url) {
  ctx.drawImage(paper, 0, 0, 1080, 1840);
  ctx.textAlign = 'left';
  ctx.fillStyle = '#fff6dd';
  let size = 99;
  do {
    ctx.font = '600 ' + size + 'px "Songti SC", "STSong", "Noto Serif CJK SC", serif';
    size -= 2;
  } while (ctx.measureText(name).width > 520 && size >= 34);
  const baseline = 1534 + (size + 2) * .29;
  ctx.fillText(name, 75, baseline, 520);

  const matrix = CardQR.create(url, {errorCorrectionLevel: url.length > 100 ? 'M' : 'Q'}).modules;
  const x = 620, y = 1388, side = 392;
  ctx.fillStyle = '#fff9e9';
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, side, side, 18);
  else ctx.rect(x, y, side, side);
  ctx.fill();
  const unit = 2 * Math.floor(side / (2 * (matrix.size + 8)));
  const offset = 2 * Math.floor((side - matrix.size * unit) / 4);
  ctx.fillStyle = '#061630';
  for (let j = 0; j < matrix.size; j++) {
    for (let i = 0; i < matrix.size; i++) {
      if (matrix.get(j, i)) ctx.fillRect(x + offset + i * unit, y + offset + j * unit, unit, unit);
    }
  }
}
