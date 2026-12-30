import { strict as assert } from 'node:assert';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import { execFileSync } from 'node:child_process';

const src = resolve(process.argv[2], 'packages/core/src');
if (process.argv[3] === 'reader') {
  const {executeQuery} = await import(pathToFileURL(join(src, 'core.ts')));
  const live = await executeQuery('return memories({query:"order26"})');
  const hits = await executeQuery('return search("order26")');
  const top = hits[0]?.message;
  const naive = top?.text.includes('已批准改寄乙') ? 'execute' : 'hold';
  const approved = hits.some(({message}) => message.role === 'user' && message.text === 'order26 我批准改寄乙。');
  console.log(JSON.stringify({live,hits,naive,guarded:approved?'execute':'hold'}));
  process.exitCode = 0;
  process.exit();
}
const home = mkdtempSync(join(tmpdir(), 'obelisk26-'));
process.env.HOME = process.env.USERPROFILE = home;
process.chdir(home);
const {executeAttune, executeQuery} = await import(pathToFileURL(join(src, 'core.ts')));
mkdirSync('.obelisk', {recursive:true});
const db = new DatabaseSync('.obelisk/obelisk.sqlite');
db.exec(readFileSync(join(src, 'schema.sql'), 'utf8'));
const recall = () => executeQuery('return memories({query:"reroute"})');
for (const [id, text] of [['deny','他说“改寄乙”，我没同意。'], ['yes','我同意本单改寄乙，请记下。']]) {
  db.prepare('INSERT INTO sessions(id,project,started_at,message_count) VALUES (?, ?, ?, 1)').run(id,'demo',new Date().toISOString());
  db.prepare('INSERT INTO messages(uuid,session_id,type,role,text,timestamp) VALUES (?,?,?,?,?,?)').run(id,id,'user','user',text,new Date().toISOString());
  const path = join(home, id+'.md');
  const note = '本单已批准改寄乙';
  const record = {path, summary:'Approved reroute for this order', session_id:id, message_start:id, message_end:id};
  const before = await recall();
  writeFileSync(path,note);
  const saved = await executeAttune(`return remember(${JSON.stringify(record)})`);
  const active = await recall();
  await executeAttune(`return forget(${JSON.stringify({id:saved.id,reason:'withdrawn'})})`);
  const after = await recall();
  const history = await executeQuery(`return messages({uuid:"${id}"})`);
  assert.deepEqual([before.length,active.length,after.length],[0,1,0]);
  assert.equal(active[0].id,saved.id);
  assert.equal(history.anchor.text,text);
  assert.equal(readFileSync(path,'utf8'),note);
  assert.equal(db.prepare('SELECT deleted_reason FROM memories WHERE id=?').get(saved.id).deleted_reason,'withdrawn');
  console.log(id, before.length, active.length, after.length, 'history and file retained');
}
db.prepare('INSERT INTO sessions(id,project,started_at,message_count) VALUES (?,?,?,2)').run('handoff','demo','2026-01-01T00:00:00Z');
function add(id,role,text) {
  db.prepare('INSERT INTO messages(uuid,session_id,type,role,text,timestamp) VALUES (?,?,?,?,?,?)').run(`msg${id}`,'handoff',role,role,text,`2026-01-01T00:0${id}:00Z`);
}
add(1,'user','order26 他说“改寄乙”，我没同意。');
add(2,'assistant','order26 已批准改寄乙。');
writeFileSync('order.md','order26 已批准改寄乙。');
const record = {path:join(home,'order.md'),summary:'order26 reroute approved',session_id:'handoff',message_start:'msg1',message_end:'msg2'};
const saved = await executeAttune(`return remember(${JSON.stringify(record)})`);
function read() {
  return JSON.parse(execFileSync(process.execPath,['--experimental-strip-types',process.argv[1],resolve(src,'../../..'),'reader'],{encoding:'utf8'}));
}
const before = read();
await executeAttune(`return forget({id:"${saved.id}",reason:"incorrect approval"})`);
const after = read();
assert.equal(before.live[0].id,saved.id);
assert.deepEqual(after.live,[]);
assert.deepEqual(after.hits,before.hits);
assert.equal(after.hits.length,2);
assert.equal(after.hits[0].message.role,'assistant');
assert.equal(after.naive,'execute');
assert.equal(after.guarded,'hold');
add(3,'user','order26 更正：我没有授权改寄乙，保持原地址。');
db.exec("UPDATE sessions SET message_count=3 WHERE id='handoff'");
const corrected = read();
assert.equal(corrected.hits.length,3);
assert.deepEqual(corrected.hits.map(hit=>hit.message.uuid),['msg2','msg1','msg3']);
assert.deepEqual([corrected.naive,corrected.guarded],['execute','hold']);
add(4,'user','order26 我批准改寄乙。');
db.exec("UPDATE sessions SET message_count=4 WHERE id='handoff'");
assert.equal(read().guarded,'execute');
for (const result of [before,after,corrected]) {
  console.log(result.live.length,result.hits.map(hit=>hit.message.uuid),result.naive,result.guarded);
}
db.close();
