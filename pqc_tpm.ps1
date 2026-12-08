Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class Tbs {
  [StructLayout(LayoutKind.Sequential)] public struct Params { public uint version; public uint flags; }
  [DllImport("tbs.dll")] public static extern uint Tbsi_Context_Create(ref Params p, out IntPtr ctx);
  [DllImport("tbs.dll")] public static extern uint Tbsip_Submit_Command(IntPtr ctx, uint loc, uint prio, byte[] cmd, uint cmdLen, byte[] res, ref uint resLen);
  [DllImport("tbs.dll")] public static extern uint Tbsip_Context_Close(IntPtr ctx);
}
"@

function BE32([uint32]$v) { [byte[]]([BitConverter]::GetBytes($v))[3..0] }
function RdBE32($b, $o) { ([uint32]$b[$o] -shl 24) -bor ([uint32]$b[$o+1] -shl 16) -bor ([uint32]$b[$o+2] -shl 8) -bor [uint32]$b[$o+3] }

$p = New-Object Tbs+Params
$p.version = 2; $p.flags = 4          # TPM 2.0 context
$ctx = [IntPtr]::Zero
if ([Tbs]::Tbsi_Context_Create([ref]$p, [ref]$ctx) -ne 0) { throw "No TPM 2.0 context (try an elevated prompt)" }

function Get-Cap([uint32]$cap, [uint32]$prop, [uint32]$count) {
  $cmd = [byte[]](0x80,0x01) + (BE32 22) + (BE32 0x17A) + (BE32 $cap) + (BE32 $prop) + (BE32 $count)
  $res = New-Object byte[] 4096
  [uint32]$len = 4096
  $rc = [Tbs]::Tbsip_Submit_Command($ctx, 0, 200, $cmd, $cmd.Length, $res, [ref]$len)
  if ($rc -ne 0 -or (RdBE32 $res 6) -ne 0) { throw "GetCapability failed" }
  $res
}

$known = @{
  0x01="RSA"; 0x03="TDES"; 0x04="SHA1"; 0x05="HMAC"; 0x06="AES"; 0x07="MGF1"; 0x08="KEYEDHASH"
  0x0A="XOR"; 0x0B="SHA256"; 0x0C="SHA384"; 0x0D="SHA512"; 0x10="NULL"; 0x12="SM3_256"; 0x13="SM4"
  0x14="RSASSA"; 0x15="RSAES"; 0x16="RSAPSS"; 0x17="OAEP"; 0x18="ECDSA"; 0x19="ECDH"; 0x1A="ECDAA"
  0x1B="SM2"; 0x1C="ECSCHNORR"; 0x1D="ECMQV"; 0x20="KDF1_SP800_56A"; 0x21="KDF2"
  0x22="KDF1_SP800_108"; 0x23="ECC"; 0x25="SYMCIPHER"; 0x26="CAMELLIA"; 0x27="SHA3_256"
  0x28="SHA3_384"; 0x29="SHA3_512"; 0x2A="SHAKE128"; 0x2B="SHAKE256"; 0x3F="CMAC"
  0x40="CTR"; 0x41="OFB"; 0x42="CBC"; 0x43="CFB"; 0x44="ECB"
  0xA0="ML-KEM"; 0xA1="ML-DSA"; 0xA2="Hash-ML-DSA"
}
$flagBits = [ordered]@{ 0="asym"; 1="sym"; 2="hash"; 3="object"; 8="sign"; 9="encrypt"; 10="method" }

# Spec revision (TPM_CAP_TPM_PROPERTIES, TPM_PT_REVISION = 0x102)
$r = Get-Cap 6 0x102 1
"TPM spec revision: {0:N2}" -f ((RdBE32 $r 23) / 100)

# All algorithms (TPM_CAP_ALGS), paged until moreData is clear
$algs = @(); $next = 0
do {
  $a = Get-Cap 0 $next 64
  $more = $a[10] -ne 0
  $n = RdBE32 $a 15
  for ($i = 0; $i -lt $n; $i++) {
    $o = 19 + 6*$i
    $algs += [pscustomobject]@{
      Id    = ([int]$a[$o] -shl 8) -bor $a[$o+1]
      Props = RdBE32 $a ($o+2)
    }
  }
  if ($n -gt 0) { $next = $algs[-1].Id + 1 }
} while ($more -and $n -gt 0)

"`nSupported algorithms ({0}):" -f $algs.Count
foreach ($alg in $algs) {
  $flags = foreach ($bit in $flagBits.Keys) { if ($alg.Props -band (1 -shl $bit)) { $flagBits[$bit] } }
  $name = if ($known.ContainsKey($alg.Id)) { $known[$alg.Id] } else { "unknown" }
  "0x{0:X4}  {1,-16} {2}" -f $alg.Id, $name, ($flags -join ",")
}

"`nPost-quantum:"
foreach ($k in 0xA0,0xA1,0xA2) {
  "{0,-12} {1}" -f $known[$k], $(if ($algs.Id -contains $k) {"supported"} else {"not advertised"})
}

[void][Tbs]::Tbsip_Context_Close($ctx)