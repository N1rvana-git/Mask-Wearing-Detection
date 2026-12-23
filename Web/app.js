App({
  globalData: {
    // 按需配置本机 WLAN 真实 IP（如 "ws://<服务器IP>:5000/ws"）；
    // 留空时优先读取 wx.getStorageSync("apiBaseUrl")，均未配置则回退至占位提示。
    apiBaseUrl: "",
    frameRate: 5
  }
});




