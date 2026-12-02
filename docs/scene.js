// Schematic with two camera projections of the same furniture and landmarks.
const canvas = document.querySelector('#scene'), ctx = canvas.getContext('2d');
const toggle = document.querySelector('#toggle');
const colors = ['#ffbe72','#89ddd0','#e39aaf'];
const anchors = [[-1.4,1.6,-1.1],[1.45,1.25,.65],[-.15,.7,1.55]];
let show = true;
function projection(view,[x,y,z]) {
  const a = view ? -.66 : .55, dx=x*Math.cos(a)-z*Math.sin(a), dz=x*Math.sin(a)+z*Math.cos(a);
  return [(view?764:251)+dx*53,285+dz*24-y*60];
}
function path(view,points,fill,stroke) {
  ctx.beginPath();
  points.forEach((p,i)=>ctx[i?'lineTo':'moveTo'](...projection(view,p)));
  if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
  ctx.strokeStyle=stroke;ctx.lineWidth=1.7;ctx.stroke();
}
function box(view,x,y,z,w,h,d,palette) {
  const a=[x,y,z], b=[x+w,y,z], c=[x+w,y,z+d], e=[x,y,z+d];
  const up=p=>[p[0],p[1]+h,p[2]];
  const side=view?[b,c]:[e,a];
  path(view,[...side,up(side[1]),up(side[0])],palette[0],'#87a79c');
  path(view,[e,c,up(c),up(e)],palette[1],'#87a79c');
  path(view,[up(a),up(b),up(c),up(e)],palette[2],'#a0bcb0');
}
function draw(){
  ctx.fillStyle='#173939';ctx.fillRect(0,0,1024,662);
  for(let v=0;v<2;v++){
    for(let i=-3;i<=3;i++){
      path(v,[[i,0,-3],[i,0,3]],null,'#3b5b55');
      path(v,[[-3,0,i],[3,0,i]],null,'#3b5b55');
    }
    box(v,-2.1,0,-1.7,1.85,1.6,.6,['#426559','#527567','#819a80']);
    box(v,-1.55,0,.4,2.3,.7,1.15,['#3f716d','#4d8982','#83aaa0']);
    box(v,1.1,0,.3,.7,1.25,.7,['#75644e','#957958','#c4a178']);
    ctx.font='21px monospace';ctx.fillStyle='#c9dfcf';ctx.fillText(v?'VIEW B':'VIEW A',v?543:31,48);
  }
  anchors.forEach((p,i)=>{
    const a=projection(0,p), b=projection(1,p);
    if(show){ctx.setLineDash([7,6]);ctx.strokeStyle=colors[i];ctx.lineWidth=2.5;ctx.beginPath();ctx.moveTo(...a);ctx.bezierCurveTo(a[0]+120,a[1]-160,b[0]-120,b[1]-160,...b);ctx.stroke();ctx.setLineDash([]);}
    for(const [x,y] of [a,b]){ctx.fillStyle=colors[i];ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.fill();}
  });
}
toggle.onclick=()=>{show=!show;toggle.textContent=show?'Hide edges':'Show edges';toggle.setAttribute('aria-pressed',String(show));draw();};
draw();
