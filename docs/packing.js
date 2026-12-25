(() => {
  const board = document.querySelector('.pack-board');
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
