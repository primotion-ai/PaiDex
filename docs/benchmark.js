(() => {
  const panel = document.querySelector('#benchmark');
  const get = selector => panel.querySelector(selector);
  // Outer / inner arc lengths in Figure 6, each normalized to 500 pairs.
  const series = [
    [['Bare tabletops',290,330],['Cloth-covered tables',141,93],['Metal workbench',34,54],['TV or kitchen fixtures',35,23]],
    [['Pick and place',61,253],['Food and tableware',71,114],['Storage and packing',87,66],['Assembly',84,13],['Games and leisure',62,14],['Desk and crafts',43,28],['Electronics',63,8],['Personal items',29,4]]
  ];
  const colors = ['#e93016','#ffbe47','#a4261c','#ff8351','#b77123','#ffd98c','#d05339','#ed9e59'];
  const examples = [
    ['Different targets in one recording','Of 82 recordings with multiple pairs, 18 vary the object or object part across 49 pairs. Compare the glasses case with the eyeglasses.'],
    ['Same instruction, different settings','32 of 285 distinct wordings recur across 133 frames. The shopping bag stays the target even as the background changes.'],
    ['Different object categories','Of 408 pairs with different object categories, 267 put both targets on one side of the hand and 141 on opposite sides. The dashed line marks the hand’s starting position.'],
    ['Same object category','In 92 pairs the category alone is insufficient. The prompt distinguishes objects by position (32), color (28), combined cues (28), or shape or quantity (4).']
  ];
  const pressed = (group,i) => panel.querySelectorAll(group+' button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
  function chart(k) {
    pressed('.bm-switch',k);
    const rows=series[k];
    const ring=(col,r)=>{
      let offset=0;
      return rows.map(([name,h,t],i)=>{
        const n=col===1?h:t;
        const arc='<circle cx="120" cy="120" r="'+r+'" pathLength="500" stroke="'+colors[i]+'" stroke-dasharray="'+(n-1)+' '+(501-n)+'" stroke-dashoffset="'+(-offset)+'" data-i="'+i+'"><title>'+name+' · '+n+(col===1?' hand':' target')+' pairs</title></circle>';
        offset+=n;
        return arc;
      }).join('');
    };
    get('svg').innerHTML='<g transform="rotate(-90 120 120)">'+ring(1,101)+ring(2,70)+'</g>';
    get('.bm-list').innerHTML=rows.map(([name,h,t],i)=>'<button type="button" data-i="'+i+'" style="--swatch:'+colors[i]+'"><span>'+name+'</span><b>'+h+'</b><b>'+t+'</b></button>').join('');
    function highlight(i) {
      panel.querySelectorAll('[data-i]').forEach(el=>el.classList.toggle('dim',i!=null&&el.dataset.i!==i));
      get('.bm-center').innerHTML=i==null?'<strong>1,000</strong>pairs':'<strong>'+rows[i][1]/5+'%</strong>hand<br><strong>'+rows[i][2]/5+'%</strong>target';
    }
    highlight(null);
    panel.querySelectorAll('[data-i]').forEach(el=>{
      for(const evt of ['pointerenter','focus','click'])el.addEventListener(evt,()=>highlight(el.dataset.i));
      for(const evt of ['pointerleave','blur'])el.addEventListener(evt,()=>highlight(null));
    });
  }
  function example(i) {
    pressed('.bm-cases',i);
    const [title,detail]=examples[i];
    const photo=get('.bm-example img');
    photo.src='assets/figures/pairs-'+'abcd'[i]+'.jpg';
    photo.alt=title+'. '+detail;
    get('.bm-example a').href=photo.src;
    get('.bm-description').innerHTML='<strong>'+title+'.</strong> '+detail;
  }
  for(const [group,fn] of [['.bm-switch',chart],['.bm-cases',example]]){
    panel.querySelectorAll(group+' button').forEach((b,i)=>b.addEventListener('click',()=>fn(i)));
    fn(0);
  }
  if('IntersectionObserver' in window){
    const observer=new IntersectionObserver(([e])=>{
      if(e.isIntersecting){panel.classList.add('visible');observer.disconnect();}
    });
    observer.observe(panel);
  }else panel.classList.add('visible');
})();
