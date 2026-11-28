function paintEndingScene(canvas, outcome) {
  const ctx = canvas.getContext("2d");
  const escaped = outcome === "escaped";
  const dead = outcome === "dead";
  const leftBehind = outcome === "left_behind";
  const exiled = outcome === "exiled";
  const insufficientWatch = outcome === "insufficient_watch";
  function rect(color, x, y, w, h) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  }
  function shape(color, points) {
    ctx.fillStyle = color;
    ctx.beginPath();
    points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.closePath();
    ctx.fill();
  }
  const horizon = escaped ? 78 : leftBehind ? 72 : 87;
  const sky = escaped ? ["#203f4c", "#40616a", "#6e8276", "#a29875", "#dfae78"] :
    leftBehind ? ["#294856", "#3c6270", "#608595", "#88a4a9", "#c5c3ac"] :
      ["#121d25", "#1b2932", "#263940", "#374b4b", "#485b55"];
  sky.forEach((color, i) => rect(color, 0, i * 19, 240, 19));
  const glow = escaped ? "#ffe3a1" : leftBehind ? "#eacfa5" : "#a5baa5";
  const sunX = escaped ? 180 : leftBehind ? 200 : 58;
  shape(glow, [[sunX-8,32],[sunX+8,32],[sunX+8,36],[sunX+12,36],[sunX+12,52],
    [sunX+8,52],[sunX+8,56],[sunX-8,56],[sunX-8,52],[sunX-12,52],[sunX-12,36],[sunX-8,36]]);
  if (!escaped && !leftBehind) rect(sky[1], sunX + 1, 31, 14, 12);
  for (let i = 0; i < 22; i++) {
    const x = (i * 71 + 13) % 230;
    const y = 6 + (i * 23) % 31;
    rect(escaped ? "#55737a" : "#60716e", x, y, i % 3 === 0 ? 2 : 1, 1);
  }
  for (let i = 0; i < 7; i++) {
    const x = (i * 51 + 6) % 215;
    const y = 51 + i * 4;
    rect(escaped ? "#c5a681" : "#667972", x, y, 22 + (i % 4) * 8, 2);
    rect(escaped ? "#b89878" : "#516560", x + 6, y + 2, 19, 1);
  }
  rect(escaped ? "#315f64" : "#233d43", 0, horizon, 240, 136 - horizon);
  for (let i = 0; i < 54; i++) {
    const x = (i * 73 + 11) % 240;
    const y = horizon + 3 + (i * 17) % (132 - horizon);
    rect(escaped ? (i % 3 === 0 ? "#a99973" : "#548281") : "#3a5457", x, y, 5 + (i % 6) * 3, 1);
  }
  if (escaped) {
    shape("#254843", [[0,76],[13,64],[24,64],[33,54],[48,54],[61,65],[75,65],[89,81],[0,81]]);
    shape("#172c31", [[93,103],[167,103],[179,97],[171,110],[103,110]]);
    rect("#d0ad73", 98, 101, 71, 3);
    rect("#d2d7b6", 120, 87, 31, 14);
    rect("#ebd69b", 118, 85, 35, 3);
    rect("#314952", 124, 90, 7, 5);
    rect("#314952", 136, 90, 9, 5);
    rect("#78694f", 144, 75, 2, 10);
    rect("#edbd77", 146, 75, 9, 4);
    rect("#a4c1aa", 56, 107, 38, 2);
    rect("#789f97", 37, 111, 31, 1);
    rect("#a4c1aa", 72, 115, 28, 1);
  } else if (leftBehind) {
    // The departing ship is already a silhouette on the horizon.
    shape("#253e49", [[171,76],[205,76],[211,73],[205,80],[175,80]]);
    rect("#47636a", 181, 69, 13, 7);
    rect("#ad935f", 186, 71, 3, 2);
    rect("#668a94", 149, 81, 25, 1);
    rect("#668a94", 133, 83, 22, 1);
    // A lone survivor watches from the abandoned pier.
    shape("#344747", [[0,103],[24,98],[44,101],[60,110],[68,136],[0,136]]);
    shape("#51463e", [[0,117],[77,92],[108,92],[52,131],[0,136]]);
    shape("#75634f", [[0,113],[77,89],[108,89],[52,125],[0,131]]);
    for (let i = 0; i < 6; i++) {
      rect("#544a3e", 12 + i * 12, 121 - i * 6, 21, 2);
    }
    rect("#423b36", 85, 103, 4, 13);
    rect("#423b36", 56, 120, 5, 13);
    rect("#172c35", 66, 82, 12, 15);
    rect("#293e43", 65, 85, 5, 9);
    rect("#b59c7a", 70, 77, 7, 6);
    rect("#252e31", 68, 75, 9, 4);
    rect("#172c35", 67, 96, 4, 7);
    rect("#172c35", 75, 96, 4, 7);
  } else if (exiled) {
    shape("#192c2c", [[0,92],[33,82],[72,83],[101,97],[139,96],[164,88],[204,96],[240,106],[240,136],[0,136]]);
    shape("#394645", [[0,111],[51,101],[78,105],[120,114],[150,105],[181,110],[202,136],[0,136]]);
    rect("#473833", 53, 72, 4, 37);
    rect("#473833", 84, 72, 4, 37);
    rect("#6a5447", 49, 76, 44, 9);
    rect("#b4795f", 57, 79, 16, 2);
    rect("#dd935f", 38, 86, 3, 5);
    rect("#dd935f", 98, 86, 3, 5);
    rect("#161f24", 147, 102, 9, 14);
    rect("#a18b74", 149, 96, 6, 6);
    rect("#161f24", 148, 115, 3, 7);
    rect("#161f24", 154, 115, 3, 6);
    ctx.globalAlpha = 0.6;
    rect("#70817a", 116, 95, 124, 3);
    rect("#70817a", 131, 109, 109, 4);
    rect("#738782", 161, 121, 79, 3);
    ctx.globalAlpha = 1;
  } else if (insufficientWatch) {
    shape("#253531", [[0,107],[55,93],[88,96],[114,89],[167,95],[206,93],[240,112],[240,136],[0,136]]);
    shape("#51463a", [[49,124],[82,104],[160,104],[191,124],[165,136],[70,136]]);
    rect("#584036", 106, 123, 28, 4);
    shape("#8e513a", [[106,124],[110,116],[114,116],[117,109],[120,117],[125,113],[130,124]]);
    rect("#d99055", 116, 119, 8, 4);
    for (const x of [82, 150]) {
      rect("#ad9276", x + 2, 99, 6, 6);
      rect("#17272a", x, 105, 11, 13);
      rect("#253538", x + 4, 116, 10, 4);
    }
    rect("#725e49", 112, 96, 16, 3);
    rect("#44382f", 114, 99, 2, 4);
    rect("#44382f", 124, 99, 2, 4);
  } else {
    shape("#2a403b", [[51,88],[74,72],[98,72],[106,62],[128,62],[143,75],[164,75],[189,89]]);
    shape("#1b2f2c", [[0,110],[28,98],[58,100],[78,92],[109,92],[142,106],[174,107],[193,119],[174,136],[0,136]]);
    shape("#34473a", [[0,114],[30,103],[52,105],[76,99],[105,99],[130,109],[117,115],[0,130]]);
    for (const [x, y] of [[16,109],[33,105],[55,111],[76,101],[104,108],[132,119],[150,117]]) {
      shape("#152824", [[x-8,y],[x-8,y-5],[x-5,y-5],[x-5,y-12],[x-3,y-12],[x-3,y-17],
        [x+2,y-17],[x+2,y-12],[x+5,y-12],[x+5,y-5],[x+8,y-5],[x+8,y]]);
      rect("#1a2520", x-1, y, 3, 4);
    }
    rect(dead ? "#66574c" : "#bb7751", 91, 115, 7, 2);
    rect(dead ? "#84918a" : "#eba36b", 93, 111, 3, 3);
    if (dead) {
      rect("#62716b", 94, 105, 4, 2);
      rect("#72817a", 98, 101, 5, 2);
    }
    ctx.globalAlpha = 0.6;
    rect("#596c63", 0, 91, 78, 2);
    rect("#596c63", 121, 104, 113, 2);
    rect("#778278", 13, 121, 142, 2);
    ctx.globalAlpha = 1;
  }
}
