process.stdin.on('data', (chunk) => {
  for (const line of String(chunk).split('\n')) {
    if (!line) continue;
    const f = JSON.parse(line);
    if (f.type === 'run') {
      process.stdout.write(JSON.stringify({type:'invoke',v:5,callId:'c1',name:'missing',args:[]}) + '\n');
    }
    if (f.type === 'invokeError') {
      process.stdout.write(JSON.stringify({type:'result',v:5,value:'ok'}) + '\n');
    }
  }
});
