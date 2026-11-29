process.stdin.on('data', (chunk) => {
  for (const line of String(chunk).split('\n')) {
    if (!line) continue;
    const frame = JSON.parse(line);
    process.stdout.write(JSON.stringify({ type: 'result', value: frame.timeoutMs }) + '\n');
  }
});
