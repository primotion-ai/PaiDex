(() => {
  const board = document.querySelector('.pack-board');
  const buttons = board.querySelectorAll('button');
  const rows = board.querySelectorAll('.pack-row');
  const photo = board.querySelector('img');
  const scenes = {
    ball: ['The pale ball circled in gold lies between the gray ball and the box.', 'Ball packing · Ep. 16 — Paidex-AR completes 1 of 4 stages. Paidex-AE completes all 4.'],
    seasoning: ['Two views per policy of the seasoning containers and box.', 'Seasoning packing · Ep. 35 — Both earn full credit. Only 1 of 3 stages still holds at the end for Paidex-AR.']
  };
  function show(button) {
    const key = button.dataset.pack;
    const values = [...board.querySelectorAll('tbody tr')].map(tr => tr.cells[button.dataset.col].textContent);
    buttons.forEach(b => b.setAttribute('aria-pressed', b === button));
    rows.forEach((row,i) => {
      row.style.setProperty('--rate', Number(values[i])/100);
      row.querySelector('b').textContent = values[i]+'%';
    });
    board.querySelector('.pack-diff').textContent = '+'+(values[2]-values[1]).toFixed(2)+' pp · AE over AR';
    const scene = key === 'mean' ? 'ball' : key;
    photo.src = 'assets/figures/packing-'+scene+'.jpg';
    photo.alt = scenes[scene][0];
    board.querySelector('.pack-note').textContent = key === 'mean' ? 'Both tasks count equally. The frames show ball packing (episode 16), where the gap is largest.' : scenes[scene][1];
  }
  buttons.forEach(b => b.addEventListener('click', () => show(b)));
  show(buttons[0]);
  if ('IntersectionObserver' in window) {
    board.classList.add('waiting');
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        board.classList.remove('waiting');
        observer.disconnect();
      }
    });
    observer.observe(board);
  }
})();
