# EVM test fixtures

Runtime bytecode of five Ethereum mainnet contracts, one hex string per file.
They were copied from the test data of
[`evm-disassembler`](https://github.com/ckoopmann/evm-disassembler)
(`testdata/<address>_encoded.txt`, commit `ca38110`), which fetched them from
mainnet with `eth_getCode`. Deployed bytecode is public chain data. The
compiler versions are the ones each contract's Solidity metadata trailer
records.

| File | Address | Contract | Compiler | Bytes |
|---|---|---|---|---|
| `weth9.hex` | `0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2` | Wrapped Ether (WETH9) | solc 0.4.x (`bzzr0` metadata) | 3124 |
| `usdc_proxy.hex` | `0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48` | USDC `FiatTokenProxy` | solc 0.4.x (`bzzr0` metadata) | 2186 |
| `zeroex_proxy.hex` | `0xDef1C0ded9bec7F1a1670819833240f027b25EfF` | 0x Exchange Proxy | solc 0.6.8 | 1229 |
| `uniswap_v3_router.hex` | `0xE592427A0AEce92De3Edee1F18E0157C05861564` | Uniswap V3 `SwapRouter` | solc 0.7.6 | 12070 |
| `seaport_1_1.hex` | `0x00000000006c3852cbEf3e08E8dF289169EdE581` | Seaport 1.1 | solc 0.8.14 | 24446 |

Together they span five compiler generations, a proxy's `DELEGATECALL`
forwarding, and Seaport's heavily inlined internal-call structure, which is
the hard case for jump-target resolution.
