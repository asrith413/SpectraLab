import {defineConfig} from "@playwright/test";
const python=process.env.SPECTRALAB_TEST_PYTHON??"uv run python";
export default defineConfig({
 testDir:"./tests",timeout:120_000,workers:1,
 use:{baseURL:"http://127.0.0.1:4178",browserName:"chromium",launchOptions:{executablePath:process.env.SPECTRALAB_CHROMIUM}},
 webServer:[
  {command:python+" -m http.server 4178 --bind 127.0.0.1 --directory out",url:"http://127.0.0.1:4178/",timeout:30_000},
  {command:python+" -m tests.start_test_api",url:"http://127.0.0.1:8000/api/v1/health",timeout:45_000}
 ]
});
