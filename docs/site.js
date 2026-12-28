
(function(){var r=document.documentElement,t=localStorage.getItem('gojo-theme');if(t)r.dataset.theme=t;
document.addEventListener('DOMContentLoaded',function(){
document.getElementById('theme').onclick=function(){var n=r.dataset.theme==='light'?'dark':'light';r.dataset.theme=n;localStorage.setItem('gojo-theme',n)};
document.getElementById('menu').onclick=function(){document.querySelector('nav.side').classList.toggle('open')};
document.querySelectorAll('pre').forEach(function(p){var b=document.createElement('button');b.className='cp';b.textContent='Copy';
b.onclick=function(){navigator.clipboard.writeText(p.querySelector('code').innerText).then(function(){b.textContent='Copied';setTimeout(function(){b.textContent='Copy'},1200)})};p.appendChild(b)});
var c=document.querySelector('nav.side a.cur');if(c)c.scrollIntoView({block:'center'});});})();
