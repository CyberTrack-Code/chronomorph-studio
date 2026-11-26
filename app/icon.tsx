import {ImageResponse} from "next/og";

export const size = {width: 64, height: 64};
export const contentType = "image/png";

export default function Icon() {
  return new ImageResponse(
    <div style={{width:64,height:64,display:"flex",alignItems:"center",justifyContent:"center",
      borderRadius:15,border:"2px solid #8572bc",background:"linear-gradient(145deg,#393050,#251f38)",
      color:"#d9c9ff",fontSize:42,fontWeight:800,lineHeight:1}}>C</div>,
    size,
  );
}
