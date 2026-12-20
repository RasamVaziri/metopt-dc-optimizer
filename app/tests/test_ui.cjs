// Local checks for the two browser trainers, using only the Node standard library.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict')
const html = fs.readFileSync(__dirname + '/../static/index.html','utf8')
const js = html.slice(html.indexOf('const SIMPLEX_INIT'))
const el={width:904, getBoundingClientRect(){return {left:0,width:904}},addEventListener(type,handler){this.press=handler}}
const box=vm.createContext({document:{getElementById(){return el}}, setFb(){}, console, assert})
vm.runInContext(js.slice(0,js.indexOf('function piyAutoStep')) + '\n' + [
'drawPiyavskii=()=>{};resetSimplex();clickPivot(0,2);assert.equal(S.errs,1);',
'clickPivot(1,1);assert.equal(S.errs,2);clickPivot(0,1);assert.equal(S.steps,1);',
'PIY={loaded:true, data:{a:0,b:1,L:10,grid_x:[0,1],grid_y:[1,2],opt_theta:0.3},pts:[[0,1],[.5,1],[1,3]],steps:0,errs:0};',
'let c=document.getElementById("piyCanvas");c.press({target:c,clientX:704});assert.equal(PIY.errs,1);',
'c.press({target:c,clientX:204});assert.equal(PIY.steps,1);console.log("UI exercises OK")'
].join('\n'),box)
