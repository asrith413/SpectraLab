import WorkspacePage from "../../../components/workspace";
export function generateStaticParams(){return ["signals","detection","experiments","datasets","models","reports","methodology","settings"].map(section=>({section}));}
export const dynamicParams=false;
export default async function Page({params}:{params:Promise<{section:string}>}){return <WorkspacePage section={(await params).section}/>;}
