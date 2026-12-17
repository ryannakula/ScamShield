const fs=require('fs'), vm=require('vm'), assert=require('assert');
const elements={};
const document={getElementById:id=>elements[id]??={value:'',replaceChildren(){},append(){}},createElement:()=>({})};
const script=fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0];
vm.runInNewContext(script,{document});
elements.edge.onclick();
assert.strictEqual(elements.result.textContent,'Flagged for review');
elements.role.onclick();
assert.strictEqual(elements.result.textContent,'Below threshold');
elements.post.value='';
elements.run.onclick();
assert.strictEqual(elements.result.textContent,'No known words');
if(!process.argv[2]) process.exit(0);
let unknown=0, count=0;
for(const line of fs.readFileSync(process.argv[2],'utf8').trim().split('\n')){
 const [text,margin]=JSON.parse(line);
 elements.post.value=text;
 elements.run.onclick();
 if(elements.result.textContent==='No known words'){unknown++;assert(margin<0)}
 else {
  assert.strictEqual(elements.result.textContent==='Flagged for review',margin>=0);
  assert(Math.abs(parseFloat(elements.score.textContent.split('Margin ')[1])-margin)<0.000501);
 }
 count++;
}
console.log({count,unknown});

assert.strictEqual(count,3904);
assert.strictEqual(unknown,0);
