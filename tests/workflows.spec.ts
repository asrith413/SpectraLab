import {expect,test} from "@playwright/test";
import {readFileSync} from "node:fs";

test("signal to decision, simulation, calibration exploration, and mobile navigation",async({page})=>{
 await page.goto("/");
 await page.getByRole("link",{name:"Launch the demo"}).click();
 const waveform=page.getByRole("img",{name:"Signal waveform",exact:true});
 await expect(waveform).toBeVisible();
 await expect(page.locator(".js-plotly-plot .scatterlayer path").first()).toBeVisible();
 await expect(page.locator(".decision-state")).toContainText(/Consistent|Suspected/);
 const score=page.locator(".score-grid b").first();
 const previous=await score.textContent();
 await page.getByRole("button",{name:"Start simulation"}).click();
 await page.getByLabel("Target SNR").fill("-7");
 await expect(page.locator(".simulation-panel").getByText(/Realized .*Estimated/)).toBeVisible();
 await expect(score).not.toHaveText(previous??"");
 await page.getByText("Explore a different threshold").click();
 const threshold=page.locator(".score-grid b").last();
 const calibrated=await threshold.textContent();
 await page.getByLabel("Override", {exact:false}).fill("0");
 await expect(threshold).toHaveText("0.00000");
 await page.getByRole("button",{name:"Reset to calibrated result"}).click();
 await expect(threshold).toHaveText(calibrated??"");
 await page.getByRole("button",{name:"I/Q scatter"}).click();
 await expect(page.getByRole("img",{name:"I/Q scatter"})).toBeVisible();
 for(const size of [{width:1440,height:900},{width:768,height:900},{width:390,height:820}]){
  await page.setViewportSize(size);
  await expect.poll(()=>page.evaluate(()=>({current:document.documentElement.scrollWidth,viewport:window.innerWidth}))).toEqual({current:size.width,viewport:size.width});
 }
 const menu=page.getByRole("button",{name:"Open navigation"});
 await menu.focus();
 await page.keyboard.press("Enter");
 await expect(page.getByRole("dialog",{name:"Workspace menu"})).toBeVisible();
 await page.keyboard.press("Escape");
 await expect(menu).toBeFocused();
 await menu.click();
 await page.getByRole("link",{name:"Experiments",exact:true}).click();
 await expect(page.getByRole("heading",{name:"Detection across nominal SNR"})).toBeVisible();
 await page.keyboard.press("Control+k");
 await expect(page.getByRole("dialog")).toBeVisible();
 await page.keyboard.press("Escape");
 await expect(page.getByRole("dialog")).toBeHidden();
 await page.emulateMedia({reducedMotion:"reduce"});
 await expect.poll(()=>menu.evaluate(button=>getComputedStyle(button).transitionDuration)).toBe("0s");
 await page.getByRole("button",{name:"Dark theme"}).click();
 await expect(page.locator("html")).toHaveAttribute("data-theme","dark");
 const contrast=await page.getByRole("heading",{name:"Detection across nominal SNR"}).evaluate(heading=>{
   function luminance(color:string){
     const channels=color.match(/\d+/g)?.slice(0,3).map(v=>Number(v)/255)??[];
     const linear=channels.map(c=>c<=.04045?c/12.92:((c+.055)/1.055)**2.4);
     return .2126*linear[0]+.7152*linear[1]+.0722*linear[2];
   }
   const foreground=luminance(getComputedStyle(heading).color),background=luminance(getComputedStyle(heading.closest(".panel")!).backgroundColor);
   return (Math.max(foreground,background)+.05)/(Math.min(foreground,background)+.05);
 });
 expect(contrast).toBeGreaterThanOrEqual(4.5);
});

test("dataset to frozen report in a private research workspace",async({page})=>{
 await page.goto("/app/datasets/");
 const header=Buffer.from("{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2, 128), }");
 const aligned=Buffer.concat([header,Buffer.alloc((16-((10+header.length+1)%16))%16,32),Buffer.from("\n")]);
 const magic=Buffer.alloc(10);Buffer.from([147,78,85,77,80,89,1,0]).copy(magic);magic.writeUInt16LE(aligned.length,8);
 const window=Buffer.alloc(1024);for(let i=0;i<256;i++)window.writeFloatLE(Math.sin(i/7),i*4);
 await page.getByLabel("Dataset name").fill("Playwright numeric import");
 await page.getByLabel("Numeric I/Q file").setInputFiles({name:"sample.npy",mimeType:"application/octet-stream",buffer:Buffer.concat([magic,aligned,window])});
 await page.getByRole("button",{name:"Validate and import"}).click();
 await expect(page.getByRole("heading",{name:"Playwright numeric import"})).toBeVisible();
 await page.getByRole("link",{name:"Experiments",exact:true}).click();
 await page.getByLabel("Epochs per model").fill("2");
 await page.getByLabel("Sources per generated class").fill("80");
 await page.getByRole("button",{name:"Review configuration"}).click();
 await page.getByRole("button",{name:"Launch experiment"}).click();
 await expect(page.getByRole("heading",{name:/Run timeline/})).toBeVisible();
 await page.reload();
 await expect(page.getByRole("heading",{name:/Run timeline · succeeded/})).toBeVisible({timeout:60_000});
 await expect(page.getByRole("heading",{name:"Per-SNR results"})).toBeVisible();
 await page.getByRole("link",{name:"Detection Lab",exact:true}).click();
 await page.getByRole("button",{name:"Run detector"}).click();
 await expect(page.locator(".decision-state")).toContainText(/Consistent|Suspected/);
 const score=await page.locator(".score-grid b").first().textContent();
 const cut=await page.locator(".score-grid b").last().textContent();
 await page.getByRole("button",{name:"Save analysis",exact:true}).click();
 await expect(page.getByRole("heading",{name:"Saved analyses"})).toBeVisible();
 const saved=page.getByRole("region",{name:"Saved analyses"}).getByRole("link",{name:/Open /});
 await expect(saved).toBeVisible();
 const url=await saved.getAttribute("href");
 await page.getByRole("link",{name:"Datasets",exact:true}).click();
 await page.goto(url!);
 await expect(page.getByRole("heading",{name:"Saved analysis",exact:true})).toBeVisible();
 await expect(page.getByText(/Immutable record/)).toBeVisible();
 await expect(page.locator(".score-grid b").first()).toHaveText(score!);
 await expect(page.locator(".score-grid b").last()).toHaveText(cut!);
 await expect(page.getByRole("button",{name:"Run detector"})).toHaveCount(0);
 await page.getByRole("button",{name:"Provenance"}).click();
 await expect(page.getByRole("dialog",{name:"Provenance"})).toBeVisible();
 await page.keyboard.press("Escape");
 await page.getByRole("link",{name:"Back to Detection Lab"}).click();
 await expect(page.getByRole("heading",{name:"Batch inference"})).toBeVisible();
 const batch=page.locator("section").filter({has:page.getByRole("heading",{name:"Batch inference"})});
 await batch.getByText("Choose signal windows").click();
 await batch.getByLabel("Batch detector").selectOption("cnn-global");
 await batch.getByRole("checkbox").first().check();
 await batch.getByRole("button",{name:"Queue batch"}).click();
 await expect(batch.getByRole("button",{name:"CSV",exact:true})).toBeVisible({timeout:60_000});
 await page.getByRole("link",{name:"Reports",exact:true}).click();
 await page.getByRole("button",{name:"Generate report"}).click();
 const pdf=page.getByRole("button",{name:"PDF",exact:true});
 await expect(pdf).toBeVisible({timeout:60_000});
 const exported=page.waitForEvent("download");
 await pdf.click();
 const download=await exported;
 expect(download.suggestedFilename()).toMatch(/\.pdf$/);
 expect(readFileSync((await download.path())!,"utf8").startsWith("%PDF")).toBeTruthy();
 const csv=page.waitForEvent("download");
 await page.getByRole("button",{name:"CSV",exact:true}).click();
 expect(readFileSync((await (await csv).path())!,"utf8")).toContain("cnn-global");
 const json=page.waitForEvent("download");
 await page.getByRole("button",{name:"JSON",exact:true}).click();
 const payload=JSON.parse(readFileSync((await (await json).path())!,"utf8"));
 expect(Object.keys(payload.evaluation)).toHaveLength(9);
 expect(payload.evaluation["cnn-global"].pooled.reference_mse).toBeNull();
});


test("confirmation results display held-out scope and a paired detector comparison",async({page})=>{
 await page.goto("/demo/?view=study");
 await expect(page.getByRole("heading",{name:"Confirmation study"})).toBeVisible();
 await expect(page.getByRole("region",{name:"Across-run method summary"})).toContainText("Known-class CNN confidence");
 await page.getByLabel("Held-out class").selectOption("64QAM");
 await page.getByLabel("Training seed").selectOption("389");
 await page.getByLabel("Detector condition",{exact:true}).selectOption("cnn-estimated");
 await page.getByLabel("Compare detector condition",{exact:true}).selectOption("dae-global");
 await expect(page.getByText(/64qam-seed-389/).first()).toBeVisible();
 await expect(page.getByRole("heading",{name:"Paired changes from AE / GLOBAL"})).toBeVisible();
 await expect(page.getByText("Comparison known FPR",{exact:true})).toBeVisible();
 const artifact=page.waitForEvent("download");
 await page.getByRole("link",{name:"PDF",exact:true}).click();
 expect((await artifact).suggestedFilename()).toBe("report.pdf");
});

test("workspace displays a connection failure and can recover from it",async({page})=>{
 await page.route("**/api/v1/workspaces",route=>route.abort("failed"));
 await page.goto("/app/");
 await expect(page.getByText("Unable to reach the research API.")).toBeVisible();
 await expect(page.getByRole("link",{name:"Open evaluated pilot"})).toBeVisible();
 await page.unroute("**/api/v1/workspaces");
 await page.getByRole("button",{name:"Retry connection"}).click();
 await expect(page.getByRole("heading",{name:"Workspace overview"})).toBeVisible();
});

test("research explorer shows measured scores and checkpoint attribution", async ({page}) => {
  await page.goto("/research/");
  await expect(page.getByRole("heading", {name:"Neural Network Explorer"})).toBeVisible();
  await expect(page.getByRole("region", {name:"Measured score comparison"})).toBeVisible();
  await page.getByLabel("Detector score").selectOption("energy-global");
  await expect(page.getByRole("heading", {name:"SpectraNet checkpoint attribution"})).toBeVisible();
  await page.getByLabel("Activation", {exact:true}).selectOption("tanh");
  await expect(page.getByText("-0.762", {exact:true})).toBeVisible();
});
