process.stdout.write(JSON.stringify({type:'agent',v:5,callId:'c1',prompt:'hello',opts:{}}) + '\n');
process.stdin.on('data', () => {});
setTimeout(() => process.exit(0), 500);
